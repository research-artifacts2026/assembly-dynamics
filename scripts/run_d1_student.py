#!/usr/bin/env python3
"""Distill privileged 4D clip descriptors into an RGB-only DINOv2 student."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from audit_oracle_coverage import build_annotation_index, video_id
from run_d1_oracle import (
    clip_state,
    fit_logistic,
    frame_times,
    metrics,
    predict,
    product_fold,
)


DESCRIPTOR_NAMES = [
    "atomic_count",
    "group_count",
    "singleton_count",
    "pair_group_count",
    "large_group_count",
    "merge_event_count",
    "unique_partition_count",
    "mean_group_count",
    "std_group_count",
    "pose_pair_count",
    "pose_mean",
    "pose_std",
    "pose_q25",
    "pose_median",
    "pose_q75",
]


def state_descriptor(state: dict) -> np.ndarray:
    final_groups = state.get("last_groups", [])
    group_sizes = [len(group) for group in final_groups]
    sequence = state.get("group_sequence", [])
    group_counts = np.asarray([len(groups) for groups in sequence], dtype=np.float64)
    pose_values = np.asarray(list(state.get("pose", {}).values()), dtype=np.float64)
    if not len(group_counts):
        group_counts = np.zeros(1)
    if not len(pose_values):
        pose_values = np.zeros(1)
    return np.asarray([
        len(state.get("last_atomic", [])),
        len(final_groups),
        sum(size == 1 for size in group_sizes),
        sum(size == 2 for size in group_sizes),
        sum(size >= 3 for size in group_sizes),
        len(state.get("merge_events", [])),
        len(set(sequence)),
        group_counts.mean(),
        group_counts.std(),
        len(state.get("pose", {})),
        pose_values.mean(),
        pose_values.std(),
        np.quantile(pose_values, 0.25),
        np.median(pose_values),
        np.quantile(pose_values, 0.75),
    ], dtype=np.float64)


def l2_normalize(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-12 else value


def visual_clip_feature(paths: list[str], data_root: Path, cache_root: Path) -> np.ndarray:
    frames = []
    for relative in paths:
        absolute = (data_root / relative).resolve()
        digest = hashlib.sha1(str(absolute).encode("utf-8")).hexdigest()
        payload = torch.load(cache_root / f"{digest}.pt", map_location="cpu", weights_only=True)
        frames.append(np.asarray(payload["global"].float().tolist(), dtype=np.float64))
    values = np.stack(frames)
    window = min(2, len(values))
    start = values[:window].mean(axis=0)
    end = values[-window:].mean(axis=0)
    mean = values.mean(axis=0)
    delta = end - start
    return np.concatenate([l2_normalize(block) for block in (mean, start, end, delta)])


def ridge_distill(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float):
    x_mean, x_std = train_x.mean(0), train_x.std(0)
    x_std[x_std < 1e-5] = 1.0
    y_mean, y_std = train_y.mean(0), train_y.std(0)
    y_std[y_std < 1e-5] = 1.0
    x_train = (train_x - x_mean) / x_std
    x_test = (test_x - x_mean) / x_std
    y_train = (train_y - y_mean) / y_std
    kernel = x_train @ x_train.T
    dual = np.linalg.solve(kernel + alpha * np.eye(len(kernel)), y_train)
    prediction = (x_test @ x_train.T @ dual) * y_std + y_mean
    return prediction


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right / denominator) if denominator > 1e-12 else 0.0


def raw_pair_features(left: np.ndarray, right: np.ndarray) -> list[float]:
    blocks = np.split(left, 4), np.split(right, 4)
    similarities = [cosine(a, b) for a, b in zip(*blocks)]
    return similarities + [float(np.mean(np.abs(left - right))), float(np.linalg.norm(left - right))]


def state_pair_features(left: np.ndarray, right: np.ndarray) -> list[float]:
    scale = np.maximum(np.maximum(np.abs(left), np.abs(right)), 1.0)
    normalized_difference = np.abs(left - right) / scale
    return [cosine(left, right), float(np.mean(normalized_difference)), *normalized_difference.tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    annotations = json.loads(args.annotations.read_text())
    _, by_video = build_annotation_index(annotations)

    clips = {}
    pairs = []
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        metadata = question["metadata"]
        product = question["product"]
        fold = product_fold(product, args.folds)
        pair_keys = []
        for side in ("a", "b"):
            vid = video_id(metadata[f"video_{side}"])
            paths = question[f"video_frames_{side}"]
            key = (vid, tuple(paths))
            pair_keys.append(key)
            if key not in clips:
                state = clip_state(by_video.get(vid, []), paths)
                clips[key] = {
                    "product": product,
                    "fold": fold,
                    "visual": visual_clip_feature(paths, data_root, args.cache_root),
                    "teacher": state_descriptor(state),
                }
        pairs.append({
            "id": question["id"],
            "product": product,
            "fold": fold,
            "left": pair_keys[0],
            "right": pair_keys[1],
            "target": int(bool(metadata["is_positive"])),
        })

    keys = list(clips)
    visual = np.stack([clips[key]["visual"] for key in keys])
    teacher = np.stack([clips[key]["teacher"] for key in keys])
    clip_folds = np.asarray([clips[key]["fold"] for key in keys])
    key_index = {key: index for index, key in enumerate(keys)}
    pair_folds = np.asarray([row["fold"] for row in pairs])
    targets = np.asarray([row["target"] for row in pairs], dtype=np.float64)
    predictions = {name: np.zeros(len(pairs)) for name in ("raw", "student", "combined")}
    descriptor_mae = []
    fold_reports = []

    for fold in range(args.folds):
        train_clips, test_clips = clip_folds != fold, clip_folds == fold
        predicted_teacher = np.zeros_like(teacher)
        predicted_teacher[train_clips] = ridge_distill(
            visual[train_clips], teacher[train_clips], visual[train_clips], args.ridge_alpha
        )
        predicted_teacher[test_clips] = ridge_distill(
            visual[train_clips], teacher[train_clips], visual[test_clips], args.ridge_alpha
        )
        descriptor_mae.append(float(np.mean(np.abs(predicted_teacher[test_clips] - teacher[test_clips]))))

        raw_features, student_features = [], []
        for row in pairs:
            left, right = key_index[row["left"]], key_index[row["right"]]
            raw_features.append(raw_pair_features(visual[left], visual[right]))
            student_features.append(state_pair_features(predicted_teacher[left], predicted_teacher[right]))
        raw_features = np.asarray(raw_features)
        student_features = np.asarray(student_features)
        combined_features = np.concatenate([raw_features, student_features], axis=1)
        train_pairs, test_pairs = pair_folds != fold, pair_folds == fold
        per_fold = {"fold": fold, "n": int(test_pairs.sum())}
        for name, features in (
            ("raw", raw_features),
            ("student", student_features),
            ("combined", combined_features),
        ):
            model = fit_logistic(features[train_pairs], targets[train_pairs], l2=0.1)
            probabilities = predict(model, features[test_pairs])
            predictions[name][test_pairs] = probabilities
            per_fold[name] = metrics(targets[test_pairs], probabilities >= 0.5)
        per_fold["descriptor_mae"] = descriptor_mae[-1]
        fold_reports.append(per_fold)

    report = {
        "protocol": {
            "name": "RGB-to-4D descriptor distillation diagnostic",
            "visual_encoder": "frozen facebook/dinov2-large globals (mean/start/end/delta)",
            "teacher_descriptors": DESCRIPTOR_NAMES,
            "student": f"dual ridge regression, alpha={args.ridge_alpha}",
            "evaluation": f"{args.folds}-fold product-disjoint OOF",
            "status": "RGB-only at OOF inference; trained with privileged 4D descriptors",
        },
        "coverage": {"unique_clips": len(clips), "d1_pairs": len(pairs)},
        "descriptor_mae_mean": float(np.mean(descriptor_mae)),
        "raw_dinov2_oof": metrics(targets, predictions["raw"] >= 0.5),
        "student_state_oof": metrics(targets, predictions["student"] >= 0.5),
        "combined_oof": metrics(targets, predictions["combined"] >= 0.5),
        "folds": fold_reports,
        "ledger": [
            {
                "id": row["id"],
                "product": row["product"],
                "fold": row["fold"],
                "target": row["target"],
                **{f"{name}_probability": float(values[index]) for name, values in predictions.items()},
            }
            for index, row in enumerate(pairs)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "descriptor_mae_mean", "raw_dinov2_oof", "student_state_oof", "combined_oof")}, indent=2))


if __name__ == "__main__":
    main()
