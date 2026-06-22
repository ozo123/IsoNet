#!/usr/bin/env python3
"""Build and train one tiny batch for every IsoNet routing variant."""

import numpy as np

from IsoNet.models.moe import collapse_hydra_prediction, is_hydra_model
from IsoNet.models.unet.model import Unet


def main():
    x = np.random.default_rng(0).normal(size=(1, 16, 16, 16, 1)).astype("float32")
    y = np.random.default_rng(1).normal(size=(1, 16, 16, 16, 1)).astype("float32")

    for mode in ("none", "moe", "hydra", "reverse_moe"):
        model = Unet(
            filter_base=4,
            depth=1,
            convs_per_depth=2,
            dropout=0.0,
            test_shape=16,
            moe_mode=mode,
            moe_num_experts=2,
            moe_top_k=1,
            reverse_min_capacity=2,
        )
        metrics = model.train_on_batch(x, y)
        prediction = model.predict(x, verbose=0)
        if is_hydra_model(model):
            prediction = collapse_hydra_prediction(prediction)
        assert prediction.shape == y.shape, (mode, prediction.shape, y.shape)
        print("%-12s output=%s train=%s" % (mode, prediction.shape, metrics))


if __name__ == "__main__":
    main()
