#!/usr/bin/env python3
"""Matched D1 controls for temporal retention, capacity, and video alignment.

The script consumes frozen per-frame DINO features and writes out-of-fold
question-level ledgers.  Every readout uses the same product folds, logistic
head, regularization, and 350-question ledger.  The control family was fixed
before executing this script; it is still reported as a post-hoc mechanism
audit relative to the original representation-ladder experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


METHODS = (
    "global",
    "global_quadratic",
    "frame_mean",
    "frame_mean_std",
    "frame_centroid",
    "frame_reverse",
    "frame_global",
    "dtw_centroid",
    "visil_chamfer",
    "raw_nearest",
    "raw_hungarian",
    "raw_no_assignment",
    "raw_composite",
)

PLANNED_CONTRASTS = (
    ("frame_centroid_minus_global", "frame_centroid", "global"),
    ("frame_mean_minus_global", "frame_mean", "global"),
    ("frame_mean_std_minus_frame_mean", "frame_mean_std", "frame_mean"),
    ("frame_centroid_minus_frame_mean_std", "frame_centroid", "frame_mean_std"),
    ("frame_centroid_minus_global_quadratic", "frame_centroid", "global_quadratic"),
    ("frame_centroid_minus_frame_reverse", "frame_centroid", "frame_reverse"),
    ("dtw_centroid_minus_global", "dtw_centroid", "global"),
    ("visil_chamfer_minus_global", "visil_chamfer", "global"),
    ("raw_composite_minus_frame_centroid", "raw_composite", "frame_centroid"),
)


def product_fold(product: str, folds: int) -> int:
    return int(hashlib.sha1(product.encode()).hexdigest()[:8], 16) % folds


def feature_path(root: Path, image: Path) -> Path:
    return root / f"{hashlib.sha1(str(image.resolve()).encode()).hexdigest()}.pt"


def spatial_pool(patches: torch.Tensor, side: int) -> torch.Tensor:
    count, width = patches.shape
    source = int(round(count ** 0.5))
    if source * source != count:
        raise ValueError(f"Expected square patch grid, got {tuple(patches.shape)}")
    grid = patches.T.reshape(1, width, source, source).float()
    pooled = F.adaptive_avg_pool2d(grid, (side, side))
    return pooled.reshape(width, side * side).T


def select_frames(values: list[torch.Tensor], maximum: int) -> list[torch.Tensor]:
    if len(values) > maximum:
        indices = torch.linspace(0, len(values) - 1, maximum).round().long().tolist()
        values = [values[index] for index in indices]
    if not values:
        raise ValueError("A clip must contain at least one cached frame")
    return values + [values[-1]] * (maximum - len(values))


def load_clip(paths: list[str], data_root: Path, cache_root: Path, frames: int, side: int):
    patches, globals_ = [], []
    for relative in paths:
        image = (data_root / relative).resolve()
        payload = torch.load(feature_path(cache_root, image), map_location="cpu", weights_only=True)
        patches.append(spatial_pool(payload["patches"], side))
        globals_.append(payload["global"].float())
    patches = select_frames(patches, frames)
    globals_ = select_frames(globals_, frames)
    frame_globals = F.normalize(torch.stack(globals_), dim=-1)
    window = min(2, frames)
    blocks = torch.stack((
        frame_globals.mean(0),
        frame_globals[:window].mean(0),
        frame_globals[-window:].mean(0),
        frame_globals[-window:].mean(0) - frame_globals[:window].mean(0),
    ))
    return F.normalize(torch.stack(patches), dim=-1), frame_globals, F.normalize(blocks, dim=-1)


def temporal_summary(values: torch.Tensor) -> np.ndarray:
    return np.asarray([
        float(values.mean()),
        float(values.std()),
        float(values[0]),
        float(values[-1]),
        float(values[-1] - values[0]),
    ], dtype=np.float64)


def raw_global_features(left: torch.Tensor, right: torch.Tensor) -> np.ndarray:
    cosine = (left.float() * right.float()).sum(-1)
    difference = (left.float() - right.float()).flatten()
    return np.concatenate((
        cosine.numpy().astype(np.float64),
        np.asarray([float(difference.abs().mean()), float(difference.norm())]),
    ))


def dtw_score(similarity: torch.Tensor) -> float:
    matrix = similarity.detach().cpu().numpy().astype(np.float64)
    rows, columns = matrix.shape
    score = np.full((rows + 1, columns + 1), -np.inf, dtype=np.float64)
    length = np.zeros((rows + 1, columns + 1), dtype=np.int64)
    score[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            choices = ((score[row - 1, column], length[row - 1, column]),
                       (score[row, column - 1], length[row, column - 1]),
                       (score[row - 1, column - 1], length[row - 1, column - 1]))
            best_score, best_length = max(choices, key=lambda value: value[0] / max(1, value[1]))
            score[row, column] = best_score + matrix[row - 1, column - 1]
            length[row, column] = best_length + 1
    return float(score[rows, columns] / max(1, length[rows, columns]))


def local_features(left: torch.Tensor, right: torch.Tensor, left_global: torch.Tensor,
                   right_global: torch.Tensor, device: torch.device) -> dict[str, np.ndarray]:
    left, right = left.to(device), right.to(device)
    left_global, right_global = left_global.to(device), right_global.to(device)
    frames = left.shape[0]

    centroid_matrix = F.normalize(left.mean(1), dim=-1) @ F.normalize(right.mean(1), dim=-1).T
    centroid = temporal_summary(centroid_matrix.diagonal())
    reverse = temporal_summary(centroid_matrix[:, torch.arange(frames - 1, -1, -1, device=device)].diagonal())
    frame_global = temporal_summary((left_global * right_global).sum(-1))

    all_similarity = torch.einsum("tpd,sqd->tspq", left, right)
    frame_similarity = 0.5 * (
        all_similarity.max(-1).values.mean(-1) + all_similarity.max(-2).values.mean(-1)
    )
    visil = np.asarray([
        float(0.5 * (frame_similarity.max(1).values.mean() + frame_similarity.max(0).values.mean())),
        float(frame_similarity.mean()),
        float(frame_similarity.diagonal().mean()),
        float(frame_similarity.diagonal().std()),
        float(frame_similarity.max()),
    ], dtype=np.float64)

    hungarian_scores, nearest_scores = [], []
    for time in range(frames):
        similarity = all_similarity[time, time]
        row, column = linear_sum_assignment(-similarity.detach().cpu().numpy())
        hungarian_scores.append(similarity[row, column].mean())
        nearest_scores.append(0.5 * (
            similarity.max(1).values.mean() + similarity.max(0).values.mean()
        ))
    hungarian = temporal_summary(torch.stack(hungarian_scores))
    nearest = temporal_summary(torch.stack(nearest_scores))

    flattened = left.reshape(-1, left.shape[-1]) @ right.reshape(-1, right.shape[-1]).T
    left_best, right_best = flattened.max(1).values, flattened.max(0).values
    clip_nearest = np.asarray([
        float(left_best.mean()),
        float(right_best.mean()),
        float(torch.cat((left_best, right_best)).std()),
    ], dtype=np.float64)

    return {
        "centroid": centroid,
        "reverse": reverse,
        "frame_global": frame_global,
        "dtw": np.asarray([dtw_score(centroid_matrix)], dtype=np.float64),
        "visil": visil,
        "nearest": nearest,
        "hungarian": hungarian,
        "no_assignment": np.concatenate((nearest, centroid)),
        "composite": np.concatenate((hungarian, centroid[:2], clip_nearest)),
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


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities >= 0.5
    labels = labels.astype(bool)
    tp = int((labels & predictions).sum())
    tn = int((~labels & ~predictions).sum())
    fp = int((~labels & predictions).sum())
    fn = int((labels & ~predictions).sum())
    return {
        "n": len(labels), "accuracy": float((labels == predictions).mean()),
        "balanced_accuracy": 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def contrast(rows: list[dict], name: str, left: str, right: str, repetitions: int, seed: int) -> dict:
    grouped: dict[str, list[int]] = {}
    for row in rows:
        target = int(row["target"])
        difference = int(row[f"{left}_probability"] >= 0.5) == target
        difference -= int(row[f"{right}_probability"] >= 0.5) == target
        grouped.setdefault(row["product"], []).append(int(difference))
    products = sorted(grouped)
    generator = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sampled = [generator.choice(products) for _ in products]
        values = [value for product in sampled for value in grouped[product]]
        estimates.append(sum(values) / len(values))
    point = sum(value for values in grouped.values() for value in values) / sum(map(len, grouped.values()))
    lower = (sum(value <= 0 for value in estimates) + 1) / (repetitions + 1)
    upper = (sum(value >= 0 for value in estimates) + 1) / (repetitions + 1)
    means = {product: sum(values) / len(values) for product, values in grouped.items()}
    return {
        "name": name, "left": left, "right": right, "mean_difference": point,
        "ci95": [percentile(estimates, 0.025), percentile(estimates, 0.975)],
        "nominal_p": min(1.0, 2.0 * min(lower, upper)),
        "product_win_tie_loss": {
            "win": sum(value > 0 for value in means.values()),
            "tie": sum(value == 0 for value in means.values()),
            "loss": sum(value < 0 for value in means.values()),
        },
        "products": len(products), "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
    }


def holm_adjust(contrasts: list[dict]) -> None:
    ordered = sorted(enumerate(contrasts), key=lambda item: item[1]["nominal_p"])
    running, total = 0.0, len(ordered)
    for rank, (index, item) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * item["nominal_p"]))
        contrasts[index]["holm_p"] = running


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--pool-side", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260901)
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    clips, pairs = {}, []
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        product, metadata = question["product"], question["metadata"]
        keys = []
        for side in ("a", "b"):
            paths = question[f"video_frames_{side}"]
            key = (metadata[f"video_{side}"], tuple(paths))
            keys.append(key)
            if key not in clips:
                clips[key] = load_clip(paths, data_root, args.feature_cache, args.frames, args.pool_side)
        pairs.append({
            "id": question["id"], "product": product,
            "fold": product_fold(product, args.folds),
            "left": keys[0], "right": keys[1],
            "target": float(bool(metadata["is_positive"])),
        })

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    features = {name: [] for name in METHODS}
    for pair in pairs:
        left_patch, left_frame_global, left_blocks = clips[pair["left"]]
        right_patch, right_frame_global, right_blocks = clips[pair["right"]]
        global_ = raw_global_features(left_blocks, right_blocks)
        local = local_features(left_patch, right_patch, left_frame_global, right_frame_global, device)
        features["global"].append(global_)
        features["global_quadratic"].append(np.concatenate((global_, global_ ** 2)))
        features["frame_mean"].append(np.concatenate((global_, local["centroid"][:1])))
        features["frame_mean_std"].append(np.concatenate((global_, local["centroid"][:2])))
        features["frame_centroid"].append(np.concatenate((global_, local["centroid"])))
        features["frame_reverse"].append(np.concatenate((global_, local["reverse"])))
        features["frame_global"].append(np.concatenate((global_, local["frame_global"])))
        features["dtw_centroid"].append(np.concatenate((global_, local["dtw"])))
        features["visil_chamfer"].append(np.concatenate((global_, local["visil"])))
        features["raw_nearest"].append(np.concatenate((global_, local["nearest"])))
        features["raw_hungarian"].append(np.concatenate((global_, local["hungarian"])))
        features["raw_no_assignment"].append(np.concatenate((global_, local["no_assignment"])))
        features["raw_composite"].append(np.concatenate((global_, local["composite"])))
    features = {name: np.stack(values) for name, values in features.items()}

    targets = np.asarray([pair["target"] for pair in pairs], dtype=np.float64)
    folds = np.asarray([pair["fold"] for pair in pairs], dtype=np.int64)
    predictions = {name: np.zeros(len(pairs), dtype=np.float64) for name in METHODS}
    fold_reports = []
    for fold in range(args.folds):
        train, test = folds != fold, folds == fold
        report = {"fold": fold, "n": int(test.sum()), "products": sorted({pairs[i]["product"] for i in np.where(test)[0]})}
        for name, values in features.items():
            model = fit_logistic(values[train], targets[train], l2=0.1)
            predictions[name][test] = predict(model, values[test])
            report[name] = metrics(targets[test], predictions[name][test])
        fold_reports.append(report)

    ledger = [
        {**pair, **{f"{name}_probability": float(predictions[name][index]) for name in METHODS}}
        for index, pair in enumerate(pairs)
    ]
    contrasts = [
        contrast(ledger, name, left, right, args.repetitions, args.bootstrap_seed + index)
        for index, (name, left, right) in enumerate(PLANNED_CONTRASTS)
    ]
    holm_adjust(contrasts)
    report = {
        "schema_version": "d1-temporal-controls-v1",
        "protocol": {
            "status": "post-hoc mechanism audit; control family fixed before execution",
            "backbone": args.backbone,
            "questions": len(pairs), "products": len({pair["product"] for pair in pairs}),
            "folds": args.folds, "frames": args.frames, "patch_grid": f"{args.pool_side}x{args.pool_side}",
            "training": "fold-local logistic classifier; L2=0.1; identical folds and optimization",
            "privileged_supervision": "none", "bootstrap_family": len(PLANNED_CONTRASTS),
        },
        "feature_dimensions": {name: int(values.shape[1]) for name, values in features.items()},
        "scores": {name: metrics(targets, probabilities) for name, probabilities in predictions.items()},
        "contrasts": contrasts, "fold_reports": fold_reports, "ledger": ledger,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({
        "protocol": report["protocol"], "feature_dimensions": report["feature_dimensions"],
        "scores": report["scores"], "contrasts": report["contrasts"],
    }, indent=2))


if __name__ == "__main__":
    main()
