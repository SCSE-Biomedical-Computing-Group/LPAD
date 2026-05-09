"""LPAD: Latent Pathology-Age Decoupling for multi-task SZ assessment."""

from lpad.config import Config, TASKS, AGE_TASK
from lpad.data import fc_to_graph, load_cobre, build_dataset
from lpad.model import LPAD, DualStreamEncoder, CIGM
from lpad.losses import (
    orthogonality_loss,
    supcon_loss_continuous,
    UncertaintyWeightedRMSE,
)
from lpad.trainer import Trainer

__all__ = [
    "Config",
    "TASKS",
    "AGE_TASK",
    "fc_to_graph",
    "load_cobre",
    "build_dataset",
    "LPAD",
    "DualStreamEncoder",
    "CIGM",
    "orthogonality_loss",
    "supcon_loss_continuous",
    "UncertaintyWeightedRMSE",
    "Trainer",
]
