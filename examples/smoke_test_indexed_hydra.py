#!/usr/bin/env python3
"""One-batch check for the per-sample score-table Hydra variant."""

import numpy as np

from IsoNet.models.moe import IndexedHydraUnet, collapse_hydra_prediction


def main():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 16, 16, 16, 1)).astype("float32")
    y = rng.normal(size=(2, 16, 16, 16, 1)).astype("float32")
    sample_ids = np.array([0, 1], dtype="int32")
    model = IndexedHydraUnet(
        num_samples=8,
        num_experts=2,
        filter_base=4,
        depth=1,
        convs_per_depth=2,
        dropout=0.0,
        test_shape=16,
    )
    print(model.train_on_batch([x, sample_ids], y))
    prediction = collapse_hydra_prediction(
        model.predict([x, sample_ids], verbose=0)
    )
    assert prediction.shape == y.shape
    print("indexed_hydra output=%s" % (prediction.shape,))


if __name__ == "__main__":
    main()
