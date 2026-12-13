#!/usr/bin/env python3
"""Two-stage Transfer Learning baseline (MobileNetV2) for German Waste Classification (EDM-71)."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torchvision import models

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataloader import (
    DEFAULT_MAPPING_PATH,
    DEFAULT_TEST_MANIFEST,
    DEFAULT_TRAIN_AUG_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    DEFAULT_WEIGHTS_PATH,
    create_dataloaders,
)
from src.models.experiment_tracker import DEFAULT_RUNS_DIR, ExperimentTracker


def set_global_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_mobilenet_v2(num_classes: int = 5, dropout: float = 0.25, pretrained: bool = True) -> nn.Module:
    """Construct MobileNetV2 with a 5-class classification head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_trainable_layers(model: nn.Module, unfreeze_last_blocks: int = 0) -> int:
    """Freeze backbone except classifier head and optional last N feature blocks."""
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    if unfreeze_last_blocks > 0:
        for block in model.features[-unfreeze_last_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    classes: Sequence[str],
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate loss, accuracy, macro F1, and per-class F1 on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = torch.argmax(logits, dim=1)
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(len(classes))), zero_division=0)

    metrics: Dict[str, float] = {
        "loss": round(avg_loss, 6),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
    }
    for idx, label in enumerate(classes):
        metrics[f"f1_{label}"] = round(float(per_class_f1[idx]), 6)

    return metrics, y_true, y_pred


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Run one training epoch and return (mean_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == targets).sum().item())
        total_samples += batch_size

    return total_loss / max(1, total_samples), correct / max(1, total_samples)


def save_test_artifacts(
    run_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
) -> None:
    """Persist detailed per-class classification report and confusion matrix on test split."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=list(classes),
        output_dict=True,
        zero_division=0,
    )
    (run_dir / "test_classification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    with (run_dir / "test_confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *classes])
        for label, row in zip(classes, cm.tolist()):
            writer.writerow([label, *row])


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_AUG_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST)
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--weights-path", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--weight-strategy", choices=("effective_number", "inverse"), default="effective_number")
    parser.add_argument("--augment-on-the-fly", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = create_dataloaders(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        test_manifest=args.test_manifest,
        mapping_path=args.mapping_path,
        weights_path=args.weights_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment_train=args.augment_on_the_fly,
        weight_strategy=args.weight_strategy,
        seed=args.seed,
        verify_files=True,
    )

    config = {
        "architecture": "mobilenet_v2",
        "pretrained": True,
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "lr_head": args.lr,
        "lr_finetune": args.lr * 0.1,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "unfreeze_blocks": args.unfreeze_blocks,
        "weight_strategy": args.weight_strategy,
        "class_weights": [round(w, 6) for w in bundle.class_weights.tolist()],
        "train_manifest": str(args.train_manifest.name),
        "train_samples": len(bundle.train.dataset),
        "val_samples": len(bundle.val.dataset),
        "test_samples": len(bundle.test.dataset),
        "augment_on_the_fly": args.augment_on_the_fly,
    }
    tracker = ExperimentTracker(
        experiment_name=f"mobilenetv2_seed{args.seed}",
        config=config,
        classes=bundle.classes,
        runs_dir=args.runs_dir,
        monitor_metric="val_macro_f1",
    )

    model = build_mobilenet_v2(num_classes=len(bundle.classes), dropout=args.dropout, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=bundle.class_weights.to(device))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    print(f"=== Run ID: {tracker.run_id} | Device: {device} ===")
    print(f"Train samples: {len(bundle.train.dataset)} | Val: {len(bundle.val.dataset)} | Test: {len(bundle.test.dataset)}")

    trainable = set_trainable_layers(model, unfreeze_last_blocks=0)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1 and args.unfreeze_blocks > 0:
            trainable = set_trainable_layers(model, unfreeze_last_blocks=args.unfreeze_blocks)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=args.lr * 0.1,
                weight_decay=args.weight_decay,
            )
            remaining_epochs = max(1, args.epochs - args.warmup_epochs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_epochs)
            print(f"-> Stage 2 Fine-Tuning: unfroze last {args.unfreeze_blocks} blocks ({trainable:,} trainable params)")

        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, bundle.train, criterion, optimizer, device, scaler)
        val_metrics, _, _ = evaluate_split(model, bundle.val, criterion, device, bundle.classes)
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - t0

        epoch_record = {
            "stage": "warmup" if epoch <= args.warmup_epochs else "finetune",
            "trainable_params": trainable,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            **{f"val_{k}": v for k, v in val_metrics.items() if k.startswith("f1_")},
            "epoch_seconds": round(elapsed, 2),
        }
        is_best = tracker.log_epoch(
            epoch=epoch,
            metrics=epoch_record,
            model=model,
            extra_state={"architecture": "mobilenet_v2", "dropout": args.dropout},
        )
        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{epoch_record['stage']}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} ({elapsed:.1f}s){star}"
        )

    best_ckpt = torch.load(tracker.best_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics, y_true, y_pred = evaluate_split(model, bundle.test, criterion, device, bundle.classes)
    save_test_artifacts(tracker.run_dir, y_true, y_pred, bundle.classes)
    summary = tracker.finalize(final_metrics=test_metrics)

    print("\n=== FINAL TEST RESULTS (Best Checkpoint Epoch {:02d}) ===".format(summary["best_epoch"]))
    print(f"Test Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Test Macro F1 : {test_metrics['macro_f1']:.4f}")
    for label in bundle.classes:
        print(f"  - F1 {label:<12}: {test_metrics[f'f1_{label}']:.4f}")
    print(f"Artifacts saved in: {tracker.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
