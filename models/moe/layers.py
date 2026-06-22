"""Sparse routing layers used at the IsoNet U-Net bottleneck."""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class ExpertMLP(tf.keras.layers.Layer):
    """Channel MLP applied independently to every 3-D bottleneck token."""

    def __init__(self, hidden_multiplier=2.0, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.hidden_multiplier = float(hidden_multiplier)
        self.activation = activation
        self.hidden = None
        self.output_projection = None

    def build(self, input_shape):
        channels = int(input_shape[-1])
        hidden_channels = max(1, int(round(channels * self.hidden_multiplier)))
        self.hidden = tf.keras.layers.Dense(
            hidden_channels, activation=self.activation, name="hidden"
        )
        self.output_projection = tf.keras.layers.Dense(channels, name="output")
        super().build(input_shape)

    def call(self, inputs):
        return self.output_projection(self.hidden(inputs))

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "hidden_multiplier": self.hidden_multiplier,
                "activation": self.activation,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class StandardMoE(tf.keras.layers.Layer):
    """Token-choice MoE: each spatial token selects its top-k experts.

    The implementation keeps a dense expert computation for portability across
    TensorFlow versions. Routing and gradients are sparse, while replacing the
    expert evaluation with grouped dispatch remains an isolated optimization.
    """

    def __init__(
        self,
        num_experts=4,
        top_k=2,
        hidden_multiplier=2.0,
        activation="relu",
        aux_loss_weight=0.01,
        residual=True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_multiplier = float(hidden_multiplier)
        self.activation = activation
        self.aux_loss_weight = float(aux_loss_weight)
        self.residual = bool(residual)
        if self.num_experts < 1:
            raise ValueError("num_experts must be positive")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.router = tf.keras.layers.Dense(self.num_experts, name="router")
        self.experts = [
            ExpertMLP(
                hidden_multiplier=self.hidden_multiplier,
                activation=self.activation,
                name="expert_%02d" % index,
            )
            for index in range(self.num_experts)
        ]

    def call(self, inputs):
        input_shape = tf.shape(inputs)
        tokens = tf.reshape(inputs, [input_shape[0], -1, input_shape[-1]])
        router_logits = self.router(tokens)
        router_probs = tf.nn.softmax(router_logits, axis=-1)

        if self.top_k < self.num_experts:
            _, indices = tf.math.top_k(router_probs, k=self.top_k)
            mask = tf.reduce_sum(
                tf.one_hot(indices, depth=self.num_experts, dtype=router_probs.dtype),
                axis=-2,
            )
            weights = router_probs * mask
            weights /= tf.reduce_sum(weights, axis=-1, keepdims=True) + 1.0e-8
        else:
            weights = router_probs
            mask = tf.ones_like(router_probs)

        expert_outputs = tf.stack(
            [expert(tokens) for expert in self.experts], axis=-2
        )
        routed = tf.reduce_sum(expert_outputs * weights[..., None], axis=-2)

        # Switch-style load-balancing objective.
        probability_fraction = tf.reduce_mean(router_probs, axis=[0, 1])
        assignment_fraction = tf.reduce_mean(mask, axis=[0, 1])
        balance_loss = self.num_experts * tf.reduce_sum(
            probability_fraction * assignment_fraction
        )
        self.add_loss(self.aux_loss_weight * balance_loss)

        if self.residual:
            routed = tokens + routed
        return tf.reshape(routed, input_shape)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_experts": self.num_experts,
                "top_k": self.top_k,
                "hidden_multiplier": self.hidden_multiplier,
                "activation": self.activation,
                "aux_loss_weight": self.aux_loss_weight,
                "residual": self.residual,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="IsoNet")
class ReverseMoE(tf.keras.layers.Layer):
    """Expert-choice MoE: every expert selects its highest-scoring tokens.

    Selection is top-capacity along the token dimension. If multiple experts
    select one token, their scores are normalized across experts. Tokens not
    selected by any expert follow the residual path unchanged.
    """

    def __init__(
        self,
        num_experts=4,
        capacity_factor=1.0,
        min_capacity=4,
        hidden_multiplier=2.0,
        activation="relu",
        coverage_loss_weight=0.01,
        residual=True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_experts = int(num_experts)
        self.capacity_factor = float(capacity_factor)
        self.min_capacity = int(min_capacity)
        self.hidden_multiplier = float(hidden_multiplier)
        self.activation = activation
        self.coverage_loss_weight = float(coverage_loss_weight)
        self.residual = bool(residual)
        if self.num_experts < 1:
            raise ValueError("num_experts must be positive")
        if self.capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")
        if self.min_capacity < 1:
            raise ValueError("min_capacity must be positive")
        self.router = tf.keras.layers.Dense(self.num_experts, name="router")
        self.experts = [
            ExpertMLP(
                hidden_multiplier=self.hidden_multiplier,
                activation=self.activation,
                name="expert_%02d" % index,
            )
            for index in range(self.num_experts)
        ]

    def call(self, inputs):
        input_shape = tf.shape(inputs)
        tokens = tf.reshape(inputs, [input_shape[0], -1, input_shape[-1]])
        scores = self.router(tokens)  # [batch, tokens, experts]
        num_tokens = tf.shape(tokens)[1]
        capacity = tf.cast(
            tf.math.ceil(
                self.capacity_factor
                * tf.cast(num_tokens, tf.float32)
                / float(self.num_experts)
            ),
            tf.int32,
        )
        capacity = tf.minimum(
            num_tokens, tf.maximum(tf.cast(self.min_capacity, tf.int32), capacity)
        )

        selection_masks = []
        for expert_index in range(self.num_experts):
            expert_scores = scores[..., expert_index]
            _, token_indices = tf.math.top_k(expert_scores, k=capacity)
            selected = tf.reduce_sum(
                tf.one_hot(token_indices, depth=num_tokens, dtype=scores.dtype),
                axis=1,
            )
            selection_masks.append(selected)
        selection = tf.stack(selection_masks, axis=-1)

        soft_selection = tf.sigmoid(scores)
        selected_scores = soft_selection * selection
        normalizer = tf.reduce_sum(selected_scores, axis=-1, keepdims=True)
        combine_weights = selected_scores / (normalizer + 1.0e-8)

        expert_outputs = tf.stack(
            [expert(tokens) for expert in self.experts], axis=-2
        )
        routed = tf.reduce_sum(
            expert_outputs * combine_weights[..., None], axis=-2
        )

        # Differentiable surrogate for the probability that no expert covers a
        # token. The hard top-k masks themselves have no useful gradient.
        uncovered_probability = tf.reduce_prod(1.0 - soft_selection, axis=-1)
        self.add_loss(
            self.coverage_loss_weight * tf.reduce_mean(uncovered_probability)
        )

        if self.residual:
            routed = tokens + routed
        return tf.reshape(routed, input_shape)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_experts": self.num_experts,
                "capacity_factor": self.capacity_factor,
                "min_capacity": self.min_capacity,
                "hidden_multiplier": self.hidden_multiplier,
                "activation": self.activation,
                "coverage_loss_weight": self.coverage_loss_weight,
                "residual": self.residual,
            }
        )
        return config
