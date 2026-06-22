from IsoNet.models.unet import builder_fullconv
from tensorflow.keras.layers import Input,Add,Conv3D,Dense,GlobalAveragePooling3D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from IsoNet.models.moe import (
    HydraMixtureLoss,
    HydraMixtureOutput,
    ReverseMoE,
    StandardMoE,
    TemperatureSoftmax,
    hydra_mae,
    hydra_mse,
)

def Unet(filter_base=32,
        depth=3,
        convs_per_depth=3,
        kernel=(3,3,3),
        batch_norm=True,
        dropout=0.3,
        pool=None,residual = True,
        last_activation = 'linear',
        loss = 'mae',
        lr = 0.0004,
        test_shape=None,
        moe_mode="none",
        moe_num_experts=4,
        moe_top_k=2,
        moe_hidden_multiplier=2.0,
        moe_aux_loss_weight=0.01,
        reverse_capacity_factor=1.0,
        reverse_min_capacity=4,
        hydra_noise_std=1.0,
        hydra_gate_temperature=1.0):

    moe_mode = (moe_mode or "none").lower().replace("-", "_")
    aliases = {
        "unet": "none",
        "standard": "moe",
        "standard_moe": "moe",
        "expert_choice": "reverse_moe",
        "reverse": "reverse_moe",
        "hydra_moe": "hydra",
    }
    moe_mode = aliases.get(moe_mode, moe_mode)
    valid_modes = {"none", "moe", "hydra", "reverse_moe"}
    if moe_mode not in valid_modes:
        raise ValueError("moe_mode must be one of %s" % sorted(valid_modes))

    if test_shape is None:
        inputs = Input((None,None,None,1))
    elif type(test_shape) is int:
        inputs = Input((test_shape,test_shape,test_shape,1))

    bottleneck_adapter = None
    if moe_mode == "moe":
        bottleneck_adapter = StandardMoE(
            num_experts=moe_num_experts,
            top_k=moe_top_k,
            hidden_multiplier=moe_hidden_multiplier,
            aux_loss_weight=moe_aux_loss_weight,
            name="standard_moe",
        )
    elif moe_mode == "reverse_moe":
        bottleneck_adapter = ReverseMoE(
            num_experts=moe_num_experts,
            capacity_factor=reverse_capacity_factor,
            min_capacity=reverse_min_capacity,
            hidden_multiplier=moe_hidden_multiplier,
            coverage_loss_weight=moe_aux_loss_weight,
            name="reverse_moe",
        )

    if moe_mode == "hydra":
        trunk = builder_fullconv.build_unet(
            filter_base, depth, convs_per_depth, kernel, batch_norm, dropout, pool,
            return_features=True,
        )
        features = trunk(inputs)
        gate_logits = Dense(moe_num_experts, name="hydra_gate_logits")(
            GlobalAveragePooling3D(name="hydra_global_pool")(features)
        )
        probabilities = TemperatureSoftmax(
            hydra_gate_temperature, name="hydra_class_probabilities"
        )(gate_logits)
        expert_predictions = []
        for expert_index in range(moe_num_experts):
            expert = Conv3D(
                filter_base,
                kernel,
                padding="same",
                activation="relu",
                name="hydra_expert_%02d_hidden" % expert_index,
            )(features)
            expert = Conv3D(
                1,
                (1, 1, 1),
                padding="same",
                activation="linear",
                name="hydra_expert_%02d_output" % expert_index,
            )(expert)
            if residual:
                expert = Add(name="hydra_expert_%02d_residual" % expert_index)(
                    [expert, inputs]
                )
            expert_predictions.append(expert)
        outputs = HydraMixtureOutput(
            moe_num_experts,
            noise_std=hydra_noise_std,
            name="hydra_mixture_output",
        )([expert_predictions, probabilities])
    else:
        unet_builder = builder_fullconv.build_unet(
            filter_base, depth, convs_per_depth, kernel, batch_norm, dropout, pool,
            bottleneck_adapter=bottleneck_adapter,
        )
        unet_out = unet_builder(inputs)
        if residual:
            outputs = Add()([unet_out, inputs])
        else:
            outputs = unet_out

    model = Model(inputs=inputs, outputs=outputs, name="isonet_%s" % moe_mode)
    optimizer = Adam(learning_rate=lr)
    if moe_mode == "hydra":
        model.compile(
            optimizer=optimizer,
            loss=HydraMixtureLoss(noise_std=hydra_noise_std),
            metrics=(hydra_mse, hydra_mae),
        )
    else:
        metrics = ('mse', 'mae') if loss in ('mae', 'mse') else ()
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model

if __name__ == "__main__":
    keras_model = Unet(filter_base=64,
        depth=3,
        convs_per_depth=3,
        kernel=(3,3,3),
        batch_norm=True,
        dropout=0.5,
        pool=(2,2,2),residual = True,
        last_activation = 'linear',
        loss = 'mae',
        lr = 0.0004)
    print(keras_model.summary())
