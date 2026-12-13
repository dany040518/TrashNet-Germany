#!/usr/bin/env python3
"""End-to-end inference, LED simulator trigger, and latency benchmark (EDM-73, EDM-74, EDM-75)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iot.fallback_policy import DEFAULT_CONFIDENCE_THRESHOLD, validate_fallback_policy
from iot.led_simulator import DEFAULT_BIN_ID, render_terminal
from iot.message_schema import build_classification_message
from src.data.augment import get_eval_transforms
from src.data.dataloader import DEFAULT_TEST_MANIFEST, load_german_classes
from src.data.preprocess import DEFAULT_SIZE, ImageInput, preprocess_image
from src.models.experiment_tracker import DEFAULT_RUNS_DIR
from src.models.train_cnn import build_mobilenet_v2

DEFAULT_MARGIN_THRESHOLD = 0.15
TARGET_END_TO_END_MS = 500.0
UX_MAX_LATENCY_MS = 1000.0


@dataclass(frozen=True)
class PredictionResult:
    """Structured output for a single waste image classification."""

    raw_top_class: str
    final_class: str
    confidence: float
    margin: float
    fallback_triggered: bool
    fallback_reason: Optional[str]
    probabilities: Dict[str, float]
    top_candidates: List[Tuple[str, float]]
    latency_ms: float


def find_latest_checkpoint(runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    """Locate the most recent best_model.pt checkpoint under models/runs/."""
    candidates = sorted(
        Path(runs_dir).glob("*/best_model.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No trained checkpoint (best_model.pt) found in {runs_dir}. Run train_cnn.py first."
        )
    return candidates[0]


class WasteClassifierPredictor:
    """Loads a trained CNN checkpoint and runs deterministic inference + IoT signaling."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
        image_size: int = DEFAULT_SIZE,
    ) -> None:
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path is not None else find_latest_checkpoint()
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)
        self.image_size = int(image_size)

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.classes: List[str] = list(checkpoint.get("classes") or load_german_classes())
        dropout = float(checkpoint.get("dropout", 0.25))

        self.model: nn.Module = build_mobilenet_v2(
            num_classes=len(self.classes),
            dropout=dropout,
            pretrained=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self._eval_transform = get_eval_transforms(size=self.image_size)
        self._warmup()

    def _warmup(self) -> None:
        """Run one dummy forward pass so CUDA/CPU kernels initialize before timing."""
        dummy = torch.zeros((1, 3, self.image_size, self.image_size), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _prepare_tensor(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                transformed = self._eval_transform(opened)
        else:
            transformed = self._eval_transform(image)

        chw = preprocess_image(transformed, size=self.image_size, resize_mode="bilinear")
        tensor = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)
        return tensor.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def predict_detailed(self, image: ImageInput) -> PredictionResult:
        """Classify an image and apply the dual-gate UNSURE fallback policy."""
        t0 = time.perf_counter()
        tensor = self._prepare_tensor(image)
        logits = self.model(tensor)
        probs_tensor = torch.softmax(logits, dim=1).squeeze(0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        probs = probs_tensor.cpu().tolist()
        ranked = sorted(zip(self.classes, probs), key=lambda item: item[1], reverse=True)
        top1_class, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_prob - top2_prob)

        fallback_reason: Optional[str] = None
        if top1_prob < self.confidence_threshold:
            fallback_reason = "LOW_CONFIDENCE"
        elif margin < self.margin_threshold:
            fallback_reason = "AMBIGUOUS_MARGIN"

        final_class = "UNSURE" if fallback_reason is not None else top1_class
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            raw_top_class=top1_class,
            final_class=final_class,
            confidence=round(float(top1_prob), 4),
            margin=round(margin, 4),
            fallback_triggered=(fallback_reason is not None),
            fallback_reason=fallback_reason,
            probabilities={label: round(float(p), 4) for label, p in ranked},
            top_candidates=[(label, round(float(p), 4)) for label, p in ranked[:2]],
            latency_ms=round(elapsed_ms, 2),
        )

    def predict_and_build_message(
        self,
        image: ImageInput,
        bin_id: str = DEFAULT_BIN_ID,
    ) -> Tuple[PredictionResult, dict]:
        """Run inference and build a schema-validated IoT/LED JSON payload (EDM-74)."""
        t0 = time.perf_counter()
        result = self.predict_detailed(image)
        total_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))

        payload = build_classification_message(
            predicted_class=result.final_class,
            confidence=result.confidence,
            bin_id=bin_id,
            threshold=self.confidence_threshold,
            latency_ms=total_ms,
        )
        validate_fallback_policy(payload, threshold=self.confidence_threshold)
        return result, payload


def predict(
    image: ImageInput,
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[str, float]:
    """Canonical Task 4.2.3 (EDM-73) function signature: predict(image) -> (class, confidence)."""
    predictor = WasteClassifierPredictor(checkpoint_path=checkpoint_path, device=device)
    result = predictor.predict_detailed(image)
    return result.final_class, result.confidence


def publish_mqtt_payload(payload: dict, broker: str = "localhost", port: int = 1883) -> bool:
    """Publish a validated payload to smartbin/{bin_id}/classification if paho-mqtt & broker exist."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        return False

    topic = f"smartbin/{payload['bin_id']}/classification"
    callback_api = getattr(mqtt, "CallbackAPIVersion", None)
    client = mqtt.Client(callback_api.VERSION2) if callback_api is not None else mqtt.Client()
    try:
        client.connect(broker, port, keepalive=15)
        info = client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1)
        info.wait_for_publish(timeout=2.0)
        client.disconnect()
        return True
    except OSError:
        return False


def benchmark_latency(
    predictor: WasteClassifierPredictor,
    test_manifest: Path = DEFAULT_TEST_MANIFEST,
    num_samples: int = 100,
    bin_id: str = DEFAULT_BIN_ID,
) -> Dict[str, object]:
    """Measure end-to-end inference + JSON signaling latency across test images (EDM-75)."""
    with Path(test_manifest).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # Pick deterministic stratified-like stride across test manifest
    stride = max(1, len(rows) // num_samples)
    selected = rows[::stride][:num_samples]

    latencies_ms: List[float] = []
    unsure_count = 0
    correct_raw = 0

    for row in selected:
        img_path = (ROOT / row["filepath"]).resolve()
        t0 = time.perf_counter()
        result, _payload = predictor.predict_and_build_message(img_path, bin_id=bin_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        if result.fallback_triggered:
            unsure_count += 1
        if result.raw_top_class == row["german_class"]:
            correct_raw += 1

    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat)
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))]
    p99 = sorted_lat[min(len(sorted_lat) - 1, int(round(0.99 * (len(sorted_lat) - 1))))]
    mean_ms = statistics.mean(sorted_lat)

    return {
        "checkpoint": str(predictor.checkpoint_path.relative_to(ROOT)),
        "device": str(predictor.device),
        "samples_benchmarked": len(selected),
        "confidence_threshold": predictor.confidence_threshold,
        "margin_threshold": predictor.margin_threshold,
        "latency_ms": {
            "mean": round(mean_ms, 2),
            "median_p50": round(p50, 2),
            "p95": round(p95, 2),
            "p99": round(p99, 2),
            "min": round(min(sorted_lat), 2),
            "max": round(max(sorted_lat), 2),
        },
        "targets_ms": {
            "architecture_budget_total": TARGET_END_TO_END_MS,
            "ux_requirement_max": UX_MAX_LATENCY_MS,
            "meets_architecture_budget_p95": bool(p95 < TARGET_END_TO_END_MS),
            "meets_ux_requirement_p95": bool(p95 < UX_MAX_LATENCY_MS),
        },
        "sample_quality_summary": {
            "raw_top1_accuracy_on_subset": round(correct_raw / max(1, len(selected)), 4),
            "unsure_routed_count": unsure_count,
            "unsure_routed_rate": round(unsure_count / max(1, len(selected)), 4),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best_model.pt")
    parser.add_argument("--image", type=Path, default=None, help="Single image path to classify")
    parser.add_argument("--bin-id", default=DEFAULT_BIN_ID, help="Smart bin ID for IoT payload")
    parser.add_argument("--demo-samples", type=int, default=5, help="Run end-to-end LED demo on N test images")
    parser.add_argument("--publish-mqtt", action="store_true", help="Also publish payloads to local MQTT broker")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark (EDM-75)")
    parser.add_argument("--benchmark-samples", type=int, default=100)
    parser.add_argument(
        "--benchmark-out",
        type=Path,
        default=ROOT / "docs" / "results" / "latency_benchmark.json",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    predictor = WasteClassifierPredictor(checkpoint_path=args.checkpoint)
    print(f"Loaded checkpoint: {predictor.checkpoint_path} | Device: {predictor.device}")

    if args.image is not None:
        result, payload = predictor.predict_and_build_message(args.image, bin_id=args.bin_id)
        render_terminal(
            payload,
            blink_on=True,
            scenario=f"Single Image Inference: {args.image} (raw_top1={result.raw_top_class}, margin={result.margin:.2f})",
        )
        if args.publish_mqtt:
            sent = publish_mqtt_payload(payload)
            print(f"MQTT published: {sent}")
        return 0

    if args.demo_samples > 0:
        with DEFAULT_TEST_MANIFEST.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        # Select one test sample per canonical German waste class
        picked = []
        for target_cls in predictor.classes:
            match = next((r for r in rows if r["german_class"] == target_cls), None)
            if match is not None:
                picked.append(match)
        for row in picked[: args.demo_samples]:
            img_path = (ROOT / row["filepath"]).resolve()
            result, payload = predictor.predict_and_build_message(img_path, bin_id=args.bin_id)
            render_terminal(
                payload,
                blink_on=True,
                scenario=(
                    f"Ground Truth: {row['german_class']} | File: {row['filepath']} "
                    f"(raw={result.raw_top_class}, p1={result.confidence:.2f}, margin={result.margin:.2f})"
                ),
            )
            if args.publish_mqtt:
                publish_mqtt_payload(payload)

    if args.benchmark:
        report = benchmark_latency(
            predictor,
            test_manifest=DEFAULT_TEST_MANIFEST,
            num_samples=args.benchmark_samples,
            bin_id=args.bin_id,
        )
        args.benchmark_out.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("\n=== END-TO-END LATENCY BENCHMARK (EDM-75) ===")
        print(json.dumps(report, indent=2))
        print(f"Saved latency report to: {args.benchmark_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
