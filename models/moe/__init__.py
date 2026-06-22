"""Mixture-of-experts building blocks for IsoNet.

Importing this package registers all custom Keras objects so models containing
the layers can be loaded without passing a ``custom_objects`` dictionary.
"""

from IsoNet.models.moe.hydra import (
    HydraMixtureLoss,
    HydraMixtureOutput,
    HydraScoreTable,
    TemperatureSoftmax,
    collapse_hydra_prediction,
    hydra_mae,
    hydra_mse,
    is_hydra_model,
)
from IsoNet.models.moe.layers import ReverseMoE, StandardMoE
from IsoNet.models.moe.indexed_hydra import IndexedHydraUnet

__all__ = [
    "HydraMixtureLoss",
    "HydraMixtureOutput",
    "HydraScoreTable",
    "IndexedHydraUnet",
    "ReverseMoE",
    "StandardMoE",
    "TemperatureSoftmax",
    "collapse_hydra_prediction",
    "hydra_mae",
    "hydra_mse",
    "is_hydra_model",
]
