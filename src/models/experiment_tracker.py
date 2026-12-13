#!/usr/bin/env python3
"""Lightweight, reproducible experiment tracker for model training runs (EDM-72)."""

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = ROOT / "models" / "runs"


def _current_git_commit() -> str:
    """Return short HEAD commit hash if inside a git repository."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except Exception:
        return "unknown"


class ExperimentTracker:
    """Logs hyperparameters, per-epoch metrics, best checkpoints, and run summaries."""

    def __init__(
        self,
        experiment_name: str,
        config: Mapping[str, Any],
        classes: Sequence[str],
        runs_dir: Path = DEFAULT_RUNS_DIR,
        monitor_metric: str = "val_macro_f1",
    ) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{experiment_name}_{timestamp}"
        self.run_dir = Path(runs_dir) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.classes = list(classes)
        self.monitor_metric = monitor_metric
        self.best_score: float = -1.0
        self.best_epoch: int = -1
        self.history: List[Dict[str, Any]] = []

        self.config_path = self.run_dir / "config.json"
        self.metrics_path = self.run_dir / "metrics.csv"
        self.summary_path = self.run_dir / "summary.json"
        self.best_checkpoint_path = self.run_dir / "best_model.pt"

        enriched_config = {
            "run_id": self.run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _current_git_commit(),
            "monitor_metric": self.monitor_metric,
            "classes": self.classes,
            **dict(config),
        }
        self.config_path.write_text(
            json.dumps(enriched_config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def log_epoch(
        self,
        epoch: int,
        metrics: Mapping[str, Any],
        model: Optional[nn.Module] = None,
        extra_state: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Record metrics for one epoch and save checkpoint if monitor_metric improved."""
        row: Dict[str, Any] = {"epoch": int(epoch), **dict(metrics)}
        self.history.append(row)
        self._write_metrics_csv()

        score = float(row[self.monitor_metric])
        is_best = score > self.best_score
        if is_best:
            self.best_score = score
            self.best_epoch = int(epoch)
            if model is not None:
                checkpoint = {
                    "run_id": self.run_id,
                    "epoch": int(epoch),
                    "best_score": self.best_score,
                    "monitor_metric": self.monitor_metric,
                    "classes": self.classes,
                    "model_state_dict": model.state_dict(),
                    **(dict(extra_state) if extra_state else {}),
                }
                torch.save(checkpoint, self.best_checkpoint_path)
        return is_best

    def _write_metrics_csv(self) -> None:
        if not self.history:
            return
        fieldnames = list(self.history[0].keys())
        with self.metrics_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def finalize(self, final_metrics: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Write final summary.json combining best validation metrics and test results."""
        best_row = next(
            (r for r in self.history if r["epoch"] == self.best_epoch),
            self.history[-1] if self.history else {},
        )
        summary = {
            "run_id": self.run_id,
            "best_epoch": self.best_epoch,
            "monitor_metric": self.monitor_metric,
            "best_val_score": self.best_score,
            "best_epoch_metrics": best_row,
            "test_metrics": dict(final_metrics) if final_metrics else {},
            "checkpoint_path": str(self.best_checkpoint_path),
        }
        self.summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return summary
