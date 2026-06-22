"""Hydra-style multi-reconstructor components for IsoNet.

Hydra (Levy et al., NeurIPS 2024) represents a heterogeneous cryo-EM dataset
with K independent neural fields and optimizes per-particle class scores with a
mixture likelihood. IsoNet operates on 3-D subtomogram pairs rather than 2-D
particle projections, so this adapter keeps the transferable pieces:

* K independent reconstruction heads;
* sample-level class probabilities;
* a log-sum-exp Gaussian mixture reconstruction objective.
"""

import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class TemperatureSoftmax(tf.keras.layers.Layer):
    def __init__(self, temperature=1.0, **kwargs):
        super().__init__(**kwargs)
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    def call(self, inputs):
        return tf.nn.softmax(inputs / self.temperature, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({"temperature": self.temperature})
        return config


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class HydraScoreTable(tf.keras.layers.Layer):
    """Paper-faithful trainable per-sample class scores.

    The stock IsoNet generator does not emit stable sample IDs, so the default
    integration uses an amortized feature gate. This layer is provided for
    experiments whose dataset yields ``(volume, sample_id), target``.
    """

    def __init__(self, num_samples, num_experts, temperature=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_samples = int(num_samples)
        self.num_experts = int(num_experts)
        self.temperature = float(temperature)
        self.score_embedding = tf.keras.layers.Embedding(
            self.num_samples,
            self.num_experts,
            embeddings_initializer="zeros",
            name="class_scores",
        )

    def call(self, sample_ids):
        sample_ids = tf.cast(tf.reshape(sample_ids, [-1]), tf.int32)
        logits = self.score_embedding(sample_ids)
        return tf.nn.softmax(logits / self.temperature, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_samples": self.num_samples,
                "num_experts": self.num_experts,
                "temperature": self.temperature,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class HydraMixtureOutput(tf.keras.layers.Layer):
    """Pack expert volumes and class probabilities into one Keras tensor.

    Channels ``[:K]`` contain expert predictions. Channels ``[K:]`` contain
    broadcast class probabilities. Packing keeps the model compatible with the
    original ``model.fit(x, y)`` and legacy HDF5 save/load path.
    """

    def __init__(self, num_experts, noise_std=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_experts = int(num_experts)
        self.noise_std = float(noise_std)

    def call(self, inputs):
        expert_predictions, probabilities = inputs
        experts = tf.concat(expert_predictions, axis=-1)
        probability_maps = probabilities[:, None, None, None, :]
        probability_maps = tf.ones_like(experts) * probability_maps
        return tf.concat([experts, probability_maps], axis=-1)

    def compute_output_shape(self, input_shape):
        expert_shapes, _ = input_shape
        shape = list(expert_shapes[0])
        shape[-1] = 2 * self.num_experts
        return tuple(shape)

    def get_config(self):
        config = super().get_config()
        config.update(
            {"num_experts": self.num_experts, "noise_std": self.noise_std}
        )
        return config


def _split_hydra_output(y_pred):
    experts, probability_maps = tf.split(y_pred, 2, axis=-1)
    probabilities = probability_maps[:, 0, 0, 0, :]
    probabilities /= tf.reduce_sum(probabilities, axis=-1, keepdims=True) + 1.0e-8
    return experts, probabilities


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class HydraMixtureLoss(tf.keras.losses.Loss):
    """Negative log likelihood of a Gaussian mixture of reconstructions."""

    def __init__(self, noise_std=1.0, name="hydra_mixture_nll", **kwargs):
        super().__init__(name=name, **kwargs)
        self.noise_std = float(noise_std)
        if self.noise_std <= 0:
            raise ValueError("noise_std must be positive")

    def call(self, y_true, y_pred):
        experts, probabilities = _split_hydra_output(y_pred)
        squared_error = tf.square(experts - y_true)
        per_expert_mse = tf.reduce_mean(squared_error, axis=[1, 2, 3])
        log_components = (
            tf.math.log(probabilities + 1.0e-8)
            - per_expert_mse / (2.0 * self.noise_std ** 2)
        )
        return -tf.reduce_mean(tf.reduce_logsumexp(log_components, axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update({"noise_std": self.noise_std})
        return config


@tf.keras.utils.register_keras_serializable(package="IsoNet")
def hydra_mae(y_true, y_pred):
    experts, probabilities = _split_hydra_output(y_pred)
    mixture = tf.reduce_sum(experts * probabilities[:, None, None, None, :], axis=-1)
    return tf.reduce_mean(tf.abs(mixture[..., None] - y_true))


@tf.keras.utils.register_keras_serializable(package="IsoNet")
def hydra_mse(y_true, y_pred):
    experts, probabilities = _split_hydra_output(y_pred)
    mixture = tf.reduce_sum(experts * probabilities[:, None, None, None, :], axis=-1)
    return tf.reduce_mean(tf.square(mixture[..., None] - y_true))


def is_hydra_model(model):
    return any(layer.name == "hydra_mixture_output" for layer in model.layers)


def collapse_hydra_prediction(prediction):
    """Convert packed Hydra output to its posterior-weighted reconstruction."""

    prediction = np.asarray(prediction)
    if prediction.shape[-1] % 2 != 0:
        raise ValueError("Hydra prediction must have 2K channels")
    num_experts = prediction.shape[-1] // 2
    experts = prediction[..., :num_experts]
    probabilities = prediction[:, 0, 0, 0, num_experts:]
    probabilities = probabilities / (
        probabilities.sum(axis=-1, keepdims=True) + 1.0e-8
    )
    mixture = np.sum(
        experts * probabilities[:, None, None, None, :], axis=-1, keepdims=True
    )
    return mixture
