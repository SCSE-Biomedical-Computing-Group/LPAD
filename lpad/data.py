"""Functional-connectivity graph construction for the COBRE dataset.

A subject's FC matrix is treated as both:
    * the node-feature matrix X in R^{N x N}, where row i is the FC profile of
      ROI i (Sec. 2.1, "node feature matrix"); and
    * the source of edge weights w on the upper-triangular pairs (i < j).

Compared to typical brain-network GNN pipelines that threshold or sparsify,
we keep the full upper triangle so the GPSConv-GINE layer sees the global
edge-weighted structure described in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from lpad.config import AGE_TASK, TASKS


@dataclass
class CobreSplit:
    """Bundle of arrays read from disk for a single dataset split."""

    fc: np.ndarray                       # (N, R, R)
    targets: Dict[str, np.ndarray]       # task_name -> (N,)


def fc_to_graph(fc: np.ndarray, sample_index: int) -> Data:
    """Convert a single FC matrix into a PyG Data object.

    The matrix is divided by its global maximum so all entries lie in [-1, 1].
    """
    fc = np.asarray(fc, dtype=np.float32)
    fc = fc / np.max(fc)
    n = fc.shape[0]

    rows, cols = np.triu_indices(n, k=1)
    edge_index = torch.from_numpy(np.stack([rows, cols], axis=0)).long()
    edge_weight = torch.from_numpy(fc[rows, cols]).float()

    return Data(
        x=torch.from_numpy(fc),
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=torch.tensor([sample_index], dtype=torch.long),
    )


def load_cobre(data_root: Path) -> CobreSplit:
    """Read X.npy and per-task Y_*.npy files into memory."""
    data_root = Path(data_root)
    fc = np.load(data_root / "X.npy").astype(np.float32)

    targets: Dict[str, np.ndarray] = {}
    for name, stem in TASKS + [AGE_TASK]:
        targets[name] = np.load(data_root / f"Y_{stem}.npy").astype(np.float32)

    if any(arr.shape[0] != fc.shape[0] for arr in targets.values()):
        raise ValueError("Number of subjects in FC and targets disagree.")

    return CobreSplit(fc=fc, targets=targets)


def build_dataset(fc: np.ndarray, indices: Sequence[int]) -> List[Data]:
    """Materialise PyG Data objects whose .y stores the within-split index.

    The actual targets are kept outside the graph and indexed via .y so that
    standardisation can be re-fit per fold without rebuilding the dataset.
    """
    return [fc_to_graph(fc[s], local_idx) for local_idx, s in enumerate(indices)]


def standardise(values: np.ndarray) -> "tuple[StandardScaler, np.ndarray]":
    """Fit a sklearn StandardScaler on a 1-D vector and return the z-scored copy."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(values.reshape(-1, 1))
    z = scaler.transform(values.reshape(-1, 1))[:, 0]
    return scaler, z


def stack_targets(targets: Dict[str, np.ndarray], indices: Iterable[int]) -> np.ndarray:
    """Helper used by the trainer to align task targets with subject indices."""
    return np.stack([targets[k][list(indices)] for k in targets], axis=1)
