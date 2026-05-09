"""Five-fold cross-validation trainer for the LPAD framework."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.stats
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from lpad.config import AGE_TASK, Config, TASKS, VL_INDEX
from lpad.data import build_dataset, load_cobre, standardise
from lpad.losses import (
    UncertaintyWeightedRMSE,
    orthogonality_loss,
    supcon_loss_continuous,
)
from lpad.model import LPAD


logger = logging.getLogger("lpad")


@dataclass
class FoldResult:
    fold: int
    best_epoch: int
    pearson: Dict[str, float]
    mae: Dict[str, float]
    rmse: Dict[str, float]


@dataclass
class CrossValSummary:
    folds: List[FoldResult] = field(default_factory=list)

    def mean_std(self, metric: str) -> Dict[str, Tuple[float, float]]:
        out: Dict[str, Tuple[float, float]] = {}
        if not self.folds:
            return out
        for task in getattr(self.folds[0], metric).keys():
            vals = np.array([getattr(f, metric)[task] for f in self.folds], dtype=np.float64)
            out[task] = (float(vals.mean()), float(vals.std(ddof=0)))
        return out


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Owns model construction, fold-level training, and evaluation."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.task_keys = [name for name, _ in TASKS] + [AGE_TASK[0]]
        self.criterion = UncertaintyWeightedRMSE()
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def run_cv(self) -> CrossValSummary:
        """Run 5-fold cross-validation end to end."""
        self._seed_everything(self.cfg.seed)
        cobre = load_cobre(self.cfg.data_root)
        n_subjects = cobre.fc.shape[0]

        kf = KFold(
            n_splits=self.cfg.num_folds,
            shuffle=True,
            random_state=self.cfg.seed,
        )

        summary = CrossValSummary()
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(np.arange(n_subjects)), 1):
            logger.info("=== Fold %d / %d ===", fold_idx, self.cfg.num_folds)
            result = self._fit_fold(fold_idx, train_idx, test_idx, cobre)
            summary.folds.append(result)
            self._log_fold(result)

        self._dump_summary(summary)
        return summary

    # ------------------------------------------------------------------
    # per-fold training
    # ------------------------------------------------------------------

    def _fit_fold(self, fold: int, train_idx: np.ndarray, test_idx: np.ndarray, cobre) -> FoldResult:
        cfg = self.cfg

        # ---- standardise per task on the training split ----
        scalers: Dict[str, StandardScaler] = {}
        train_targets: Dict[str, np.ndarray] = {}
        test_targets: Dict[str, np.ndarray] = {}
        for k in self.task_keys:
            scaler, z_train = standardise(cobre.targets[k][train_idx])
            scalers[k] = scaler
            train_targets[k] = z_train
            test_targets[k] = scaler.transform(cobre.targets[k][test_idx].reshape(-1, 1))[:, 0]

        train_targets_t = {k: torch.from_numpy(v).float().to(self.device) for k, v in train_targets.items()}
        test_targets_t = {k: torch.from_numpy(v).float().to(self.device) for k, v in test_targets.items()}

        # ---- datasets / loaders ----
        train_set = build_dataset(cobre.fc, train_idx)
        test_set = build_dataset(cobre.fc, test_idx)
        train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False)

        # ---- model & optimiser ----
        model = LPAD(
            num_rois=cfg.num_rois,
            hidden_dim=cfg.hidden_dim,
            head_hidden=cfg.head_hidden,
            topk_ratio=cfg.topk_ratio,
            dropout=cfg.dropout,
            gps_heads=cfg.gps_heads,
            num_primary_tasks=len(TASKS),
        ).to(self.device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay_l2,
        )

        best = FoldResult(
            fold=fold,
            best_epoch=0,
            pearson={k: -float("inf") for k in self.task_keys},
            mae={k: float("inf") for k in self.task_keys},
            rmse={k: float("inf") for k in self.task_keys},
        )
        best_score = -float("inf")

        for epoch in range(1, cfg.num_epochs + 1):
            train_loss = self._train_one_epoch(model, optimizer, train_loader, train_targets_t)
            metrics = self._evaluate(model, test_loader, test_targets_t, scalers)

            score = self._composite_score(metrics["pearson"])
            improved = score > best_score
            if improved:
                best_score = score
                best = FoldResult(
                    fold=fold,
                    best_epoch=epoch,
                    pearson=metrics["pearson"],
                    mae=metrics["mae"],
                    rmse=metrics["rmse"],
                )
                if cfg.save_checkpoints:
                    torch.save(
                        {"epoch": epoch, "model_state_dict": model.state_dict()},
                        cfg.output_dir / f"checkpoint_fold{fold}.pt",
                    )

            self._log_epoch(fold, epoch, train_loss, metrics, improved)

        return best

    # ------------------------------------------------------------------
    # train / eval steps
    # ------------------------------------------------------------------

    def _train_one_epoch(
        self,
        model: LPAD,
        optimizer: torch.optim.Optimizer,
        loader: DataLoader,
        target_tensors: Dict[str, torch.Tensor],
    ) -> float:
        cfg = self.cfg
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            optimizer.zero_grad()

            outputs = model(
                batch.x.float(),
                batch.edge_index,
                batch.edge_weight,
                batch.batch,
                mixup=cfg.mixup,
                mixup_alpha=cfg.mixup_alpha,
            )

            sample_idx = batch.y.view(-1)
            targets = [target_tensors[k][sample_idx] for k in self.task_keys]

            loss = self.criterion(
                outputs.preds,
                targets,
                model.log_vars,
                mixup_lam=outputs.mixup_lam,
                mixup_index=outputs.mixup_index,
            )
            loss = loss + cfg.lambda_ortho * orthogonality_loss(outputs.z_path, outputs.z_age)
            loss = loss + cfg.lambda_supcon * supcon_loss_continuous(
                outputs.z_path,
                target_tensors[self.task_keys[VL_INDEX]][sample_idx],
                threshold=cfg.supcon_threshold,
                temperature=cfg.supcon_temperature,
            )
            loss = loss + self._custom_l2(model)

            loss.backward()
            optimizer.step()

            running_loss += float(loss.detach())
            n_batches += 1

        return running_loss / max(n_batches, 1)

    @torch.no_grad()
    def _evaluate(
        self,
        model: LPAD,
        loader: DataLoader,
        target_tensors: Dict[str, torch.Tensor],
        scalers: Dict[str, StandardScaler],
    ) -> Dict[str, Dict[str, float]]:
        model.eval()
        preds_per_task: Dict[str, List[float]] = {k: [] for k in self.task_keys}
        truth_per_task: Dict[str, List[float]] = {k: [] for k in self.task_keys}

        for batch in loader:
            batch = batch.to(self.device)
            outputs = model(
                batch.x.float(),
                batch.edge_index,
                batch.edge_weight,
                batch.batch,
                mixup=False,
            )
            sample_idx = batch.y.view(-1)
            for t, k in enumerate(self.task_keys):
                pred_z = outputs.preds[t].view(-1).cpu().numpy()
                target_z = target_tensors[k][sample_idx].view(-1).cpu().numpy()
                # invert scaler so MAE/RMSE are reported in original units
                preds_per_task[k].extend(scalers[k].inverse_transform(pred_z.reshape(-1, 1))[:, 0])
                truth_per_task[k].extend(scalers[k].inverse_transform(target_z.reshape(-1, 1))[:, 0])

        pearson, mae, rmse = {}, {}, {}
        for k in self.task_keys:
            p = np.asarray(preds_per_task[k], dtype=np.float64)
            y = np.asarray(truth_per_task[k], dtype=np.float64)
            if np.std(p) < 1e-9 or np.std(y) < 1e-9:
                pearson[k] = 0.0
            else:
                pearson[k] = float(scipy.stats.pearsonr(p, y)[0])
            mae[k] = float(np.mean(np.abs(p - y)))
            rmse[k] = float(np.sqrt(np.mean((p - y) ** 2)))

        return {"pearson": pearson, "mae": mae, "rmse": rmse}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _custom_l2(self, model: torch.nn.Module) -> torch.Tensor:
        """L2 over all non-bias parameters; mirrors the reference run's penalty."""
        cfg = self.cfg
        if cfg.custom_l2 == 0.0:
            return next(model.parameters()).new_zeros(())
        l2 = next(model.parameters()).new_zeros(())
        for name, param in model.named_parameters():
            if "bias" not in name:
                l2 = l2 + 0.5 * cfg.custom_l2 * param.pow(2).sum()
        return l2

    def _composite_score(self, pearson: Dict[str, float]) -> float:
        """Selection score that weights the VL task more heavily, matching the
        original early-stopping criterion."""
        weights = {k: (3.0 if k == self.task_keys[VL_INDEX] else 1.0) for k in self.task_keys}
        # exclude AGE from selection
        weights[AGE_TASK[0]] = 0.0
        return float(sum(weights[k] * pearson[k] for k in self.task_keys))

    def _seed_everything(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------

    def _log_epoch(
        self,
        fold: int,
        epoch: int,
        train_loss: float,
        metrics: Dict[str, Dict[str, float]],
        improved: bool,
    ) -> None:
        record = {
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "improved": improved,
            **{f"corr_{k}": v for k, v in metrics["pearson"].items()},
            **{f"mae_{k}": v for k, v in metrics["mae"].items()},
        }
        with (self.cfg.output_dir / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")

        primary = ", ".join(
            f"{k}={metrics['pearson'][k]:+.3f}" for k in self.task_keys if k != AGE_TASK[0]
        )
        flag = "*" if improved else " "
        logger.info("[fold %d][ep %02d]%s loss=%.4f | %s", fold, epoch, flag, train_loss, primary)

    def _log_fold(self, result: FoldResult) -> None:
        primary = ", ".join(
            f"{k}={result.pearson[k]:+.3f}" for k in self.task_keys if k != AGE_TASK[0]
        )
        logger.info(
            "Fold %d best @ epoch %d | %s", result.fold, result.best_epoch, primary,
        )

    def _dump_summary(self, summary: CrossValSummary) -> None:
        out: Dict[str, Dict[str, Tuple[float, float]]] = {
            "pearson": summary.mean_std("pearson"),
            "mae": summary.mean_std("mae"),
            "rmse": summary.mean_std("rmse"),
        }
        path = self.cfg.output_dir / "summary.json"
        with path.open("w") as f:
            json.dump(out, f, indent=2)
        logger.info("Wrote %s", path)
