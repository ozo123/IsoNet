"""Paper-faithful indexed Hydra adapter for custom IsoNet experiments."""

from tensorflow.keras.layers import Add, Conv3D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from IsoNet.models.moe.hydra import (
    HydraMixtureLoss,
    HydraMixtureOutput,
    HydraScoreTable,
    hydra_mae,
    hydra_mse,
)
from IsoNet.models.unet import builder_fullconv


def IndexedHydraUnet(
    num_samples,
    num_experts=4,
    filter_base=32,
    depth=3,
    convs_per_depth=3,
    kernel=(3, 3, 3),
    batch_norm=True,
    dropout=0.3,
    pool=None,
    residual=True,
    noise_std=1.0,
    gate_temperature=1.0,
    lr=0.0004,
    test_shape=None,
):
    """Build an IsoNet model with Hydra's per-sample score table.

    Inputs are ``[volume, sample_id]``. The data loader must keep a stable
    integer ID in ``[0, num_samples)`` for every training subtomogram.
    """

    if test_shape is None:
        volume = Input((None, None, None, 1), name="volume")
    else:
        volume = Input(
            (test_shape, test_shape, test_shape, 1), name="volume"
        )
    sample_id = Input((), dtype="int32", name="sample_id")

    trunk = builder_fullconv.build_unet(
        filter_base,
        depth,
        convs_per_depth,
        kernel,
        batch_norm,
        dropout,
        pool,
        return_features=True,
    )
    features = trunk(volume)
    probabilities = HydraScoreTable(
        num_samples,
        num_experts,
        temperature=gate_temperature,
        name="hydra_score_table",
    )(sample_id)

    predictions = []
    for expert_index in range(num_experts):
        prediction = Conv3D(
            filter_base,
            kernel,
            padding="same",
            activation="relu",
            name="hydra_expert_%02d_hidden" % expert_index,
        )(features)
        prediction = Conv3D(
            1,
            (1, 1, 1),
            padding="same",
            name="hydra_expert_%02d_output" % expert_index,
        )(prediction)
        if residual:
            prediction = Add(name="hydra_expert_%02d_residual" % expert_index)(
                [prediction, volume]
            )
        predictions.append(prediction)

    output = HydraMixtureOutput(
        num_experts, noise_std=noise_std, name="hydra_mixture_output"
    )([predictions, probabilities])
    model = Model(
        inputs=[volume, sample_id], outputs=output, name="isonet_indexed_hydra"
    )
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=HydraMixtureLoss(noise_std=noise_std),
        metrics=(hydra_mse, hydra_mae),
    )
    return model
