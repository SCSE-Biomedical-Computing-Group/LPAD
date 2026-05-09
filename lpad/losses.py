"""Latent regularisation losses and uncertainty-weighted multi-task loss.

  * orthogonality_loss        -> Eq. 1 (cosine penalty between z^p and z^a)
  * supcon_loss_continuous    -> Eq. 2 (supervised contrastive with VL anchor)
  * UncertaintyWeightedRMSE   -> Eq. 6 (homoscedastic uncertainty weighting)

The contrastive variant adapts Khosla et al. (NeurIPS'20) to a continuous
target by treating subjects whose target distance is below `threshold` as
positives, mirroring the |y_i - y_j| < eps condition in the manuscript.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Latent regularisation
# ---------------------------------------------------------------------------


def orthogonality_loss(z_path: torch.Tensor, z_age: torch.Tensor) -> torch.Tensor:
    """Sample-wise |cos(z^p_b, z^a_b)| averaged over the batch (Eq. 1)."""
    z_p = F.normalize(z_path, p=2, dim=1)
    z_a = F.normalize(z_age, p=2, dim=1)
    cos = (z_p * z_a).sum(dim=1).abs()
    return cos.mean()


def supcon_loss_continuous(
    features: torch.Tensor,
    anchor_targets: torch.Tensor,
    *,
    threshold: float = 0.10,
    temperature: float = 0.07,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Continuous-anchor supervised contrastive loss (Eq. 2).

    Args:
        features: graph-level pathology embeddings, shape (B, D).
        anchor_targets: standardised anchor scores, shape (B,) — VL by default.
        threshold: epsilon used to define positives P(i).
        temperature: softmax temperature tau.
    """
    batch_size = features.size(0)
    if batch_size < 2:
        return features.new_zeros(())

    z = F.normalize(features, p=2, dim=1)
    sim = z @ z.t() / temperature                                # (B, B)

    y = anchor_targets.view(-1, 1)
    self_mask = torch.eye(batch_size, device=z.device)
    pos_mask = (torch.abs(y - y.t()) < threshold).float() * (1.0 - self_mask)

    # exp-sum over non-self pairs (denominator of Eq. 2)
    exp_sim = torch.exp(sim) * (1.0 - self_mask)
    log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)
    log_prob = sim - log_denom                                   # diagonals are unused

    pos_count = pos_mask.sum(dim=1)
    has_pos = (pos_count > 0).float()
    if has_pos.sum() < eps:
        return features.new_zeros(())

    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_count.clamp(min=eps)
    # Anchors without positives contribute 0 (instead of NaN); the outer
    # average is over the full batch to match the reference implementation
    # against which lambda_supcon=0.1 was calibrated.
    return -(mean_log_prob_pos * has_pos).sum() / batch_size


# ---------------------------------------------------------------------------
# Multi-task uncertainty weighting
# ---------------------------------------------------------------------------


class UncertaintyWeightedRMSE(nn.Module):
    """Homoscedastic uncertainty weighting around per-task RMSE (Eq. 6).

    The log-variance parameters live on the model itself (so they are saved /
    optimised alongside the rest of the network), and are passed in here at
    each call. This module simply combines them with the task RMSEs.
    """

    def forward(
        self,
        preds: Sequence[torch.Tensor],
        targets: Sequence[torch.Tensor],
        log_vars: torch.Tensor,
        mixup_lam: float | None = None,
        mixup_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert len(preds) == len(targets) == log_vars.numel()
        total = preds[0].new_zeros(())
        for t, (p, y) in enumerate(zip(preds, targets)):
            y = y.view_as(p).float()
            if mixup_lam is not None and mixup_index is not None:
                y_shuffled = y[mixup_index]
                rmse = (
                    mixup_lam * torch.sqrt(((p - y) ** 2).mean())
                    + (1.0 - mixup_lam) * torch.sqrt(((p - y_shuffled) ** 2).mean())
                )
            else:
                rmse = torch.sqrt(((p - y) ** 2).mean())
            total = total + torch.exp(-log_vars[t]) * rmse + log_vars[t]
        return total
