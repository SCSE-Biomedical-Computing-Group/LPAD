"""Hyperparameter configuration for the LPAD framework.

The eight prediction targets follow Sec. 3.1 of the paper:
  * Clinical (PANSS): POS, NEG, TOT, GEN
  * Cognitive: PS, ATT, WM, VL
plus an auxiliary AGE regression target used to supervise the age stream
(see Sec. 2.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


# Eight primary tasks, paired with the .npy filename stem under the data root.
#
# Note on the ATT column: the paper reports an "Attention" (ATT) task whose
# values come from the BACS Symbol Coding T-score (assesses attention and
# information-processing speed). On disk that vector is stored as
# `Y_BACS.npy`, while `Y_ATT.npy` holds the raw MCCB attention measure that
# still contains 9999 sentinel codes for missing values. Reproducing Table 1
# therefore requires the BACS file.
TASKS: List[Tuple[str, str]] = [
    ("POS", "positive"),
    ("NEG", "negative"),
    ("TOT", "total"),
    ("GEN", "general"),
    ("PS",  "PS"),
    ("ATT", "BACS"),
    ("WM",  "WM"),
    ("VL",  "VL"),
]
AGE_TASK: Tuple[str, str] = ("AGE", "age")

CLINICAL_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
COGNITIVE_INDICES: Tuple[int, ...] = (4, 5, 6, 7)
VL_INDEX: int = 7  # supervised-contrastive anchor (Sec. 2.1, Eq. 2)


@dataclass
class Config:
    """All knobs needed to reproduce the COBRE results (Tables 1-3)."""

    # ---- data ----
    data_root: Path = Path("./data/COBRE")   # override via --data-root
    num_rois: int = 264                      # Power-264 atlas

    # ---- backbone ----
    hidden_dim: int = 64
    gps_heads: int = 2
    head_hidden: int = 96
    topk_ratio: float = 0.9
    dropout: float = 0.6

    # ---- objective (Eq. 7) ----
    lambda_ortho: float = 0.05
    lambda_supcon: float = 0.10
    supcon_temperature: float = 0.07
    supcon_threshold: float = 0.10           # eps in P(i) definition (Sec. 2.1)
    weight_decay_l2: float = 1e-3            # legacy term inside Adam
    custom_l2: float = 1e-3                  # kept for parity with reference run

    # ---- mixup (Sec. 2.3) ----
    mixup: bool = True
    mixup_alpha: float = 1.0

    # ---- optimisation ----
    lr: float = 5e-4
    batch_size: int = 20
    num_epochs: int = 60
    num_folds: int = 5
    seed: int = 42

    # ---- output ----
    output_dir: Path = Path("./runs/lpad_cobre")
    save_checkpoints: bool = True

    # ---- runtime ----
    device: str = "cuda"
    num_workers: int = 0

    # convenience
    task_names: List[str] = field(default_factory=lambda: [t[0] for t in TASKS] + [AGE_TASK[0]])

    @property
    def num_tasks(self) -> int:
        """8 primary + 1 auxiliary age task."""
        return len(TASKS) + 1
