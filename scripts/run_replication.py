#!/usr/bin/env python3
"""Run the frozen DINOv2-L representation ladder on Assembly101."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from transformers import AutoImageProcessor, Dinov2Model


METHODS = ("clip_global", "frame_centroid", "raw_patch_composite")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_frames(clip: dict, data_root: Path, frame_root: Path) -> list[Path]:
    output_dir = frame_root / clip["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [output_dir / f"{index:02d}.jpg" for index in range(1, clip["frames"] + 1)]
    if all(path.exists() for path in expected):
        return expected
    video_path = data_root / clip["video"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    timestamps = np.linspace(
        clip["start_seconds"], clip["end_seconds"], clip["frames"], endpoint=False
    )
    try:
        for timestamp, target in zip(timestamps, expected):
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None or not cv2.imwrite(str(target), frame):
                raise RuntimeError(f"Frame extraction failed for {clip['id']} at {timestamp:.3f}s")
    finally:
        capture.release()
    if not all(path.exists() for path in expected):
        raise RuntimeError(f"Frame extraction failed for {clip['id']}")
    return expected


def spatial_pool(patches: torch.Tensor, side: int = 8) -> torch.Tensor:
    frames, tokens, width = patches.shape
    source_side = int(round(tokens ** 0.5))
    if source_side * source_side != tokens:
        raise ValueError(f"Expected square token grid, got {tokens}")
    grid = patches.transpose(1, 2).reshape(frames, width, source_side, source_side)
    pooled = F.adaptive_avg_pool2d(grid.float(), (side, side))
    return F.normalize(pooled.flatten(2).transpose(1, 2), dim=-1)


def encode_clip(paths: list[Path], processor, model, device: torch.device, batch_size: int) -> dict:
    patch_batches, global_batches = [], []
    for start in range(0, len(paths), batch_size):
        images = [Image.open(path).convert("RGB") for path in paths[start : start + batch_size]]
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            hidden = model(pixel_values=pixel_values).last_hidden_state
        global_batches.append(F.normalize(hidden[:, 0].float(), dim=-1).cpu())
        patch_batches.append(hidden[:, 1:].float().cpu())
    globals_ = torch.cat(global_batches)
    patches = spatial_pool(torch.cat(patch_batches), side=8)
    window = min(2, len(globals_))
    blocks = torch.stack(
        (
            globals_.mean(0),
            globals_[:window].mean(0),
            globals_[-window:].mean(0),
            globals_[-window:].mean(0) - globals_[:window].mean(0),
        )
    )
    return {"patches": patches.half(), "globals": F.normalize(blocks, dim=-1).half()}


def temporal_summary(values: torch.Tensor) -> np.ndarray:
    return np.asarray(
        [float(values.mean()), float(values.std()), float(values[0]), float(values[-1]), float(values[-1] - values[0])],
        dtype=np.float64,
    )


def global_features(left: torch.Tensor, right: torch.Tensor) -> np.ndarray:
    a, b = left.float(), right.float()
    cosine = (a * b).sum(-1)
    difference = (a - b).flatten()
    return np.asarray([*cosine.tolist(), float(difference.abs().mean()), float(difference.norm())], dtype=np.float64)


def representation_features(left: dict, right: dict) -> dict[str, np.ndarray]:
    global_value = global_features(left["globals"], right["globals"])
    a, b = left["patches"].float(), right["patches"].float()
    hungarian_scores, centroid_scores = [], []
    for frame_a, frame_b in zip(a, b):
        similarity = frame_a @ frame_b.T
        rows, columns = linear_sum_assignment(-similarity.numpy())
        hungarian_scores.append(similarity[rows, columns].mean())
        centroid_scores.append(F.cosine_similarity(frame_a.mean(0)[None], frame_b.mean(0)[None]).squeeze(0))
    hungarian = temporal_summary(torch.stack(hungarian_scores))
    centroid = temporal_summary(torch.stack(centroid_scores))
    all_similarity = a.reshape(-1, a.shape[-1]) @ b.reshape(-1, b.shape[-1]).T
    left_best, right_best = all_similarity.max(1).values, all_similarity.max(0).values
    clip_nearest = np.asarray(
        [float(left_best.mean()), float(right_best.mean()), float(torch.cat((left_best, right_best)).std())],
        dtype=np.float64,
    )
    return {
        "clip_global": global_value,
        "frame_centroid": np.concatenate((global_value, centroid)),
        "raw_patch_composite": np.concatenate((global_value, hungarian, centroid[:2], clip_nearest)),
    }


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 0.1, steps: int = 2500) -> dict:
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0
    z = np.concatenate((np.ones((len(x), 1)), (x - mean) / std), axis=1)
    weights = np.zeros(z.shape[1], dtype=np.float64)
    for iteration in range(steps):
        logits = np.clip(z @ weights, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = z.T @ (probabilities - y) / len(y)
        gradient[1:] += l2 * weights[1:]
        weights -= (0.15 / math.sqrt(1.0 + iteration / 250.0)) * gradient
    return {"mean": mean, "std": std, "weights": weights}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    z = np.concatenate((np.ones((len(x), 1)), (x - model["mean"]) / model["std"]), axis=1)
    logits = np.clip(z @ model["weights"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def metrics(y: np.ndarray, probability: np.ndarray) -> dict:
    prediction = probability >= 0.5
    return {"n": int(len(y)), "correct": int((prediction == y).sum()), "accuracy": float((prediction == y).mean())}


def cluster_bootstrap(rows: list[dict], method: str, baseline: str, repetitions: int, seed: int) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["toy_id"]].append(row)
    toys = sorted(grouped)

    def difference(sampled: list[str]) -> float:
        selected = [row for toy in sampled for row in grouped[toy]]
        method_correct = np.mean([(row[f"{method}_probability"] >= 0.5) == row["target"] for row in selected])
        baseline_correct = np.mean([(row[f"{baseline}_probability"] >= 0.5) == row["target"] for row in selected])
        return float(method_correct - baseline_correct)

    observed = difference(toys)
    generator = np.random.default_rng(seed)
    draws = np.asarray([difference(generator.choice(toys, size=len(toys), replace=True).tolist()) for _ in range(repetitions)])
    p_value = min(1.0, 2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())))
    return {
        "method": method,
        "baseline": baseline,
        "accuracy_difference": observed,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "two_sided_p": p_value,
        "cluster": "toy_id",
        "repetitions": repetitions,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-large")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    set_seed(args.seed)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.work_root.mkdir(parents=True, exist_ok=True)
    frame_root, feature_root = args.work_root / "frames", args.work_root / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.model, cache_dir=args.work_root / "model_cache")
    model = Dinov2Model.from_pretrained(args.model, cache_dir=args.work_root / "model_cache", torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()

    features = {}
    for index, clip in enumerate(manifest["clips"].values(), start=1):
        cache_path = feature_root / f"{clip['id']}.pt"
        if cache_path.exists():
            features[clip["id"]] = torch.load(cache_path, map_location="cpu")
        else:
            frames = extract_frames(clip, args.data_root, frame_root)
            features[clip["id"]] = encode_clip(frames, processor, model, device, args.batch_size)
            torch.save(features[clip["id"]], cache_path)
        print(f"[assembly101-features] {index}/{len(manifest['clips'])}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pair_features = {name: [] for name in METHODS}
    for row in manifest["pairs"]:
        values = representation_features(features[row["left"]], features[row["right"]])
        for name in METHODS:
            pair_features[name].append(values[name])
    x = {name: np.stack(values) for name, values in pair_features.items()}
    y = np.asarray([row["target"] for row in manifest["pairs"]], dtype=np.float64)
    folds = np.asarray([row["fold"] for row in manifest["pairs"]], dtype=np.int64)
    probabilities = {name: np.zeros(len(y), dtype=np.float64) for name in METHODS}
    fold_reports = []
    for fold in sorted(set(folds.tolist())):
        train, test = folds != fold, folds == fold
        fold_row = {"fold": int(fold), "n": int(test.sum())}
        for name in METHODS:
            classifier = fit_logistic(x[name][train], y[train], l2=0.1)
            probabilities[name][test] = predict(classifier, x[name][test])
            fold_row[name] = metrics(y[test], probabilities[name][test])
        fold_reports.append(fold_row)

    ledger = []
    for index, row in enumerate(manifest["pairs"]):
        ledger.append({**row, **{f"{name}_probability": float(probabilities[name][index]) for name in METHODS}})
    scores = {name: metrics(y, probabilities[name]) for name in METHODS}
    contrasts = [
        cluster_bootstrap(ledger, "frame_centroid", "clip_global", args.bootstrap, args.seed + 1),
        cluster_bootstrap(ledger, "raw_patch_composite", "frame_centroid", args.bootstrap, args.seed + 2),
        cluster_bootstrap(ledger, "raw_patch_composite", "clip_global", args.bootstrap, args.seed + 3),
    ]
    report = {
        "schema_version": "assembly101-dinov2l-replication-v1",
        "protocol": {
            **manifest["protocol"],
            "visual_encoder": args.model,
            "frozen_encoder": True,
            "spatial_pool": "16x16 native patches to 8x8",
            "classifier": "fold-local L2 logistic regression (l2=0.1)",
            "privileged_supervision": "none",
        },
        "coverage": {"toys": len(manifest["selection"]["selected_toys"]), "videos": len(manifest["videos"]), "clips": len(manifest["clips"]), "pairs": len(manifest["pairs"])},
        "scores": scores,
        "contrasts": contrasts,
        "folds": fold_reports,
        "ledger": ledger,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "toy_id", "fold", "target", *[f"{name}_probability" for name in METHODS]])
        writer.writeheader()
        writer.writerows([{key: row[key] for key in writer.fieldnames} for row in ledger])
    print(json.dumps({"coverage": report["coverage"], "scores": scores, "contrasts": contrasts}, indent=2))


if __name__ == "__main__":
    main()
