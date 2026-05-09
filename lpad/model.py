"""LPAD model: dual-stream graph encoder, CIGM, and per-task heads.

References (as numbered in the manuscript):
    Sec. 2.1  Latent decoupling via dual-stream graph encoding.
    Sec. 2.2  Clinically-Informed Gated Modulation (CIGM).
    Sec. 2.3  Joint optimisation with manifold mixup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    GINEConv,
    GPSConv,
    TopKPooling,
    global_mean_pool,
)

from lpad.config import CLINICAL_INDICES, COGNITIVE_INDICES


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------


class DualStreamEncoder(nn.Module):
    """Single graph stream: GPSConv-GINE -> GATConv (Sec. 2.1).

    Two independent instances are used in the full LPAD model to produce the
    pathology and age node-level representations H^p and H^a.
    """

    def __init__(self, in_dim: int, out_dim: int, gps_heads: int = 2):
        super().__init__()
        gine_mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, in_dim),
        )
        self.gps = GPSConv(in_dim, GINEConv(gine_mlp, edge_dim=1), heads=gps_heads)
        self.gat = GATConv(in_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        edge_attr = edge_weight.view(-1, 1)
        h = F.relu(self.gps(x, edge_index, batch, edge_attr=edge_attr))
        h = F.relu(self.gat(h, edge_index, edge_weight))
        return h


class CIGM(nn.Module):
    """Clinically-Informed Gated Modulation (Eqs. 3-5).

        v_i = W_v h^a_i
        g_i = sigma(w_g^T h^p_i)
        h~^p_i = h^p_i + g_i * v_i

    A scalar gate driven by the pathology stream selectively reintroduces age
    context without letting it contribute beyond a subordinate role.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.proj_age = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, 1, bias=False)

    def forward(self, h_path: torch.Tensor, h_age: torch.Tensor) -> torch.Tensor:
        v = self.proj_age(h_age)
        g = torch.sigmoid(self.gate(h_path))
        return h_path + g * v


# ---------------------------------------------------------------------------
# Forward output container
# ---------------------------------------------------------------------------


@dataclass
class LPADOutputs:
    """Structured forward() return; replaces the long tuple of the reference code."""

    preds: List[torch.Tensor]                    # length = num_tasks (incl. age)
    z_path: torch.Tensor                         # graph-level pathology embedding
    z_age: torch.Tensor                          # graph-level age embedding
    mixup_lam: Optional[float]
    mixup_index: Optional[torch.Tensor]


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class LPAD(nn.Module):
    """End-to-end LPAD network for nine joint regression targets."""

    def __init__(
        self,
        num_rois: int = 264,
        hidden_dim: int = 64,
        head_hidden: int = 96,
        topk_ratio: float = 0.9,
        dropout: float = 0.6,
        gps_heads: int = 2,
        num_primary_tasks: int = 8,
    ):
        super().__init__()
        self.num_rois = num_rois
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.num_primary_tasks = num_primary_tasks
        self.num_tasks = num_primary_tasks + 1                        # + AGE

        self.path_stream = DualStreamEncoder(num_rois, hidden_dim, gps_heads)
        self.age_stream = DualStreamEncoder(num_rois, hidden_dim, gps_heads)

        self.cigm_clinical = CIGM(hidden_dim)
        self.cigm_cognitive = CIGM(hidden_dim)

        # One TopK pool per primary task; the auxiliary age head bypasses TopK.
        self.task_pools = nn.ModuleList(
            TopKPooling(hidden_dim, ratio=topk_ratio, multiplier=1, nonlinearity=torch.sigmoid)
            for _ in range(num_primary_tasks)
        )

        kept_nodes = math.ceil(topk_ratio * num_rois)
        feat_dim = kept_nodes * hidden_dim
        self.kept_nodes = kept_nodes

        self.task_heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(feat_dim, head_hidden),
                nn.Linear(head_hidden, 1),
            )
            for _ in range(num_primary_tasks)
        )
        # Age head is fed z^a directly per Fig. 1 caption.
        self.age_head = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden),
            nn.Linear(head_hidden, 1),
        )

        # Homoscedastic uncertainty log-variances (Eq. 6).
        self.log_vars = nn.Parameter(torch.zeros(self.num_tasks))

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _flatten_per_graph(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Reshape (sum_b N_b, hidden) -> (B, N_b * hidden) for fixed N_b."""
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        return x.view(num_graphs, -1)

    def _apply_pool(
        self,
        index: int,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h_p, _, _, b_p, _, _ = self.task_pools[index](h, edge_index, edge_weight, batch)
        return self._flatten_per_graph(h_p, b_p)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        batch: torch.Tensor,
        *,
        mixup: bool = False,
        mixup_alpha: float = 1.0,
    ) -> LPADOutputs:
        # --- 1. dual-stream node-level encoding ---
        h_path = self.path_stream(x, edge_index, edge_weight, batch)
        h_age = self.age_stream(x, edge_index, edge_weight, batch)

        # --- 2. graph-level embeddings used by L_ortho / L_supcon ---
        z_path = global_mean_pool(h_path, batch)
        z_age = global_mean_pool(h_age, batch)

        # --- 3. CIGM modulation (two parameter sets per task group) ---
        h_clin = self.cigm_clinical(h_path, h_age)
        h_cog = self.cigm_cognitive(h_path, h_age)

        per_task_h: List[torch.Tensor] = [None] * self.num_primary_tasks
        for i in CLINICAL_INDICES:
            per_task_h[i] = h_clin
        for i in COGNITIVE_INDICES:
            per_task_h[i] = h_cog

        # --- 4. per-task TopK pooling ---
        task_feats: List[torch.Tensor] = [
            self._apply_pool(i, per_task_h[i], edge_index, edge_weight, batch)
            for i in range(self.num_primary_tasks)
        ]
        # Age head input: graph-level z^a (no TopK; Fig. 1 caption).
        all_feats = task_feats + [z_age]

        # --- 5. manifold mixup on post-pooled features (Sec. 2.3) ---
        lam_value: Optional[float] = None
        index: Optional[torch.Tensor] = None
        if self.training and mixup and all_feats[0].size(0) > 1:
            from numpy.random import beta as _beta
            lam_value = float(_beta(mixup_alpha, mixup_alpha))
            index = torch.randperm(all_feats[0].size(0), device=x.device)
            all_feats = [lam_value * f + (1.0 - lam_value) * f[index] for f in all_feats]

        # --- 6. heads ---
        preds: List[torch.Tensor] = []
        for i, feat in enumerate(all_feats[:-1]):
            feat = F.dropout(F.relu(feat), p=self.dropout, training=self.training)
            preds.append(self.task_heads[i](feat))
        age_feat = F.dropout(F.relu(all_feats[-1]), p=self.dropout, training=self.training)
        preds.append(self.age_head(age_feat))

        return LPADOutputs(
            preds=preds,
            z_path=z_path,
            z_age=z_age,
            mixup_lam=lam_value,
            mixup_index=index,
        )
