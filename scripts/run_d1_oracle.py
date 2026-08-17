#!/usr/bin/env python3
"""Product-disjoint D1 oracle using time-matched 4D annotations.

The script never uses benchmark step IDs as model inputs. Annotation frames are
retrieved only from video IDs and benchmark timestamps. This is still a
privileged-information diagnostic because masks, part identities, and 6DoF poses
are unavailable to an RGB-only model at test time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_oracle_coverage import build_annotation_index, frame_times, video_id


def atomic_parts(groups: list[str]) -> frozenset[str]:
    values = set()
    for group in groups:
        values.update(item.strip() for item in str(group).split(",") if item.strip())
    return frozenset(values)


def canonical_groups(groups: list[str]) -> frozenset[tuple[str, ...]]:
    return frozenset(
        tuple(sorted(item.strip() for item in str(group).split(",") if item.strip()))
        for group in groups
    )


def canonical_connections(connections: list) -> frozenset[tuple[str, str]]:
    values = set()
    for edge in connections or []:
        if isinstance(edge, (list, tuple)) and len(edge) >= 2:
            left = ",".join(sorted(str(edge[0]).split(",")))
            right = ",".join(sorted(str(edge[1]).split(",")))
            values.add(tuple(sorted((left, right))))
    return frozenset(values)


def jaccard(left, right) -> float:
    left, right = set(left), set(right)
    if not left and not right:
        return 1.0
    return len(left & right) / max(1, len(left | right))


def nearest_frames(records: list[dict], times: list[float]) -> list[dict]:
    frames = [frame for row in records for frame in row.get("frames", [])]
    timed = [frame for frame in frames if frame.get("frame_time") is not None]
    if not timed or not times:
        return []
    return [min(timed, key=lambda frame: abs(float(frame["frame_time"]) - t)) for t in times]


def pose_geometry(frame: dict) -> dict[tuple[str, str], float]:
    groups = [",".join(sorted(str(group).split(","))) for group in frame.get("parts", [])]
    poses = frame.get("extrinsics", [])
    centers = {}
    for group, pose in zip(groups, poses):
        try:
            array = np.asarray(pose, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if array.shape == (4, 4) and np.isfinite(array).all():
            centers[group] = array[:3, 3]
    distances = {}
    keys = sorted(centers)
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            distance = float(np.linalg.norm(centers[left] - centers[right]))
            if math.isfinite(distance) and distance > 1e-8:
                distances[(left, right)] = distance
    if distances:
        scale = float(np.median(list(distances.values())))
        if scale > 1e-8:
            distances = {key: value / scale for key, value in distances.items()}
    return distances


def pose_similarity(left: dict, right: dict) -> tuple[float, float]:
    common = sorted(set(left) & set(right))
    union = set(left) | set(right)
    coverage = len(common) / max(1, len(union))
    if not common:
        return 0.0, coverage
    errors = [abs(math.log(max(left[key], 1e-8) / max(right[key], 1e-8))) for key in common]
    return math.exp(-float(np.median(errors))), coverage


def clip_state(records: list[dict], paths: list[str]) -> dict:
    selected = nearest_frames(records, frame_times(paths))
    if not selected:
        return {"frames": 0}
    first, last = selected[0], selected[-1]
    group_sequence = [canonical_groups(frame.get("parts", [])) for frame in selected]
    connection_sequence = [
        canonical_connections(frame.get("connections", [])) for frame in selected
    ]
    pose_sequence = [pose_geometry(frame) for frame in selected]
    merge_events = set()
    connection_events = set()
    for previous, current in zip(group_sequence, group_sequence[1:]):
        previous_atomic = set().union(*map(set, previous)) if previous else set()
        for group in current - previous:
            sources = [source for source in previous if set(source) & set(group)]
            if len(sources) >= 2 and set(group) <= previous_atomic:
                merge_events.add(group)
    for previous, current in zip(connection_sequence, connection_sequence[1:]):
        connection_events.update(current - previous)
    first_groups = canonical_groups(first.get("parts", []))
    last_groups = canonical_groups(last.get("parts", []))
    return {
        "frames": len(selected),
        "first_groups": first_groups,
        "last_groups": last_groups,
        "first_atomic": atomic_parts(first.get("parts", [])),
        "last_atomic": atomic_parts(last.get("parts", [])),
        "first_connections": canonical_connections(first.get("connections", [])),
        "last_connections": canonical_connections(last.get("connections", [])),
        "group_delta": frozenset(last_groups - first_groups),
        "connection_delta": frozenset(
            canonical_connections(last.get("connections", []))
            - canonical_connections(first.get("connections", []))
        ),
        "pose": pose_geometry(last),
        "group_sequence": group_sequence,
        "connection_sequence": connection_sequence,
        "pose_sequence": pose_sequence,
        "merge_events": frozenset(merge_events),
        "connection_events": frozenset(connection_events),
    }


FEATURE_NAMES = [
    "final_group_jaccard",
    "final_atomic_jaccard",
    "final_connection_jaccard",
    "group_delta_jaccard",
    "connection_delta_jaccard",
    "pose_similarity",
    "pose_coverage",
    "group_count_similarity",
    "connection_count_similarity",
    "any_partition_match",
    "partition_set_jaccard",
    "group_sequence_chamfer",
    "group_sequence_dtw",
    "connection_sequence_chamfer",
    "connection_sequence_dtw",
    "merge_event_jaccard",
    "connection_event_jaccard",
    "pose_sequence_chamfer",
]


def count_similarity(left, right) -> float:
    return 1.0 - abs(len(left) - len(right)) / max(1, len(left), len(right))


def sequence_chamfer(left: list, right: list, similarity=jaccard) -> float:
    if not left or not right:
        return 0.0
    left_score = np.mean([max(similarity(value, other) for other in right) for value in left])
    right_score = np.mean([max(similarity(value, other) for other in left) for value in right])
    return float((left_score + right_score) / 2.0)


def sequence_dtw(left: list, right: list, similarity=jaccard) -> float:
    if not left or not right:
        return 0.0
    costs = np.full((len(left) + 1, len(right) + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0.0
    for i, value in enumerate(left, start=1):
        for j, other in enumerate(right, start=1):
            local = 1.0 - similarity(value, other)
            costs[i, j] = local + min(costs[i - 1, j], costs[i, j - 1], costs[i - 1, j - 1])
    return math.exp(-float(costs[-1, -1]) / max(len(left), len(right)))


def pose_sequence_chamfer(left: list[dict], right: list[dict]) -> float:
    def similarity(value, other):
        return pose_similarity(value, other)[0]

    return sequence_chamfer(left, right, similarity)


def pair_features(left: dict, right: dict) -> list[float]:
    pose_sim, pose_cov = pose_similarity(left.get("pose", {}), right.get("pose", {}))
    return [
        jaccard(left.get("last_groups", []), right.get("last_groups", [])),
        jaccard(left.get("last_atomic", []), right.get("last_atomic", [])),
        jaccard(left.get("last_connections", []), right.get("last_connections", [])),
        jaccard(left.get("group_delta", []), right.get("group_delta", [])),
        jaccard(left.get("connection_delta", []), right.get("connection_delta", [])),
        pose_sim,
        pose_cov,
        count_similarity(left.get("last_groups", []), right.get("last_groups", [])),
        count_similarity(left.get("last_connections", []), right.get("last_connections", [])),
        float(bool(set(left.get("group_sequence", [])) & set(right.get("group_sequence", [])))),
        jaccard(set(left.get("group_sequence", [])), set(right.get("group_sequence", []))),
        sequence_chamfer(left.get("group_sequence", []), right.get("group_sequence", [])),
        sequence_dtw(left.get("group_sequence", []), right.get("group_sequence", [])),
        sequence_chamfer(left.get("connection_sequence", []), right.get("connection_sequence", [])),
        sequence_dtw(left.get("connection_sequence", []), right.get("connection_sequence", [])),
        jaccard(left.get("merge_events", []), right.get("merge_events", [])),
        jaccard(left.get("connection_events", []), right.get("connection_events", [])),
        pose_sequence_chamfer(left.get("pose_sequence", []), right.get("pose_sequence", [])),
    ]


def product_fold(product: str, folds: int) -> int:
    digest = hashlib.sha1(product.encode()).hexdigest()
    return int(digest[:8], 16) % folds


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 0.1, steps: int = 2500) -> dict:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    z = (x - mean) / std
    z = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    weights = np.zeros(z.shape[1], dtype=np.float64)
    for iteration in range(steps):
        logits = np.clip(z @ weights, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = z.T @ (probabilities - y) / len(y)
        gradient[1:] += l2 * weights[1:]
        rate = 0.15 / math.sqrt(1.0 + iteration / 250.0)
        weights -= rate * gradient
    return {"mean": mean, "std": std, "weights": weights}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x - model["mean"]) / model["std"]
    z = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    logits = np.clip(z @ model["weights"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    labels, predictions = labels.astype(int), predictions.astype(int)
    tp = int(((labels == 1) & (predictions == 1)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return {
        "n": len(labels),
        "accuracy": float((labels == predictions).mean()),
        "balanced_accuracy": (tpr + tnr) / 2.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    questions = json.loads(args.benchmark.read_text())
    annotations = json.loads(args.annotations.read_text())
    _, records_by_video = build_annotation_index(annotations)
    examples = []
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        metadata = question["metadata"]
        vid_a, vid_b = video_id(metadata["video_a"]), video_id(metadata["video_b"])
        state_a = clip_state(records_by_video.get(vid_a, []), question["video_frames_a"])
        state_b = clip_state(records_by_video.get(vid_b, []), question["video_frames_b"])
        if not state_a.get("frames") or not state_b.get("frames"):
            continue
        examples.append({
            "id": question["id"],
            "product": question["product"],
            "target": int(bool(metadata["is_positive"])),
            "features": pair_features(state_a, state_b),
            "fold": product_fold(question["product"], args.folds),
        })

    x = np.asarray([row["features"] for row in examples], dtype=np.float64)
    y = np.asarray([row["target"] for row in examples], dtype=np.float64)
    folds = np.asarray([row["fold"] for row in examples], dtype=np.int64)
    probabilities = np.zeros(len(examples), dtype=np.float64)
    fold_reports = []
    fold_models = []
    for fold in range(args.folds):
        train, test = folds != fold, folds == fold
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        model = fit_logistic(x[train], y[train])
        probabilities[test] = predict(model, x[test])
        report = metrics(y[test], probabilities[test] >= 0.5)
        report.update({
            "fold": fold,
            "products": sorted({examples[i]["product"] for i in np.where(test)[0]}),
            "weights": {
                "bias": float(model["weights"][0]),
                **{name: float(value) for name, value in zip(FEATURE_NAMES, model["weights"][1:])},
            },
        })
        fold_reports.append(report)
        fold_models.append(model)

    predictions = probabilities >= 0.5
    majority = np.full(len(y), int(y.mean() >= 0.5))
    exact_partition = np.asarray([row["features"][0] == 1.0 for row in examples])
    any_partition = np.asarray([
        bool(row["features"][FEATURE_NAMES.index("any_partition_match")])
        for row in examples
    ])
    report = {
        "protocol": {
            "name": "D1 privileged 4D oracle",
            "retrieval": "video ID + benchmark timestamps only; benchmark step IDs unused",
            "evaluation": f"{args.folds}-fold product-disjoint out-of-fold logistic regression",
            "features": FEATURE_NAMES,
            "status": "diagnostic upper bound; not comparable to RGB-only leaderboard",
        },
        "coverage": {"questions_total": 350, "questions_evaluated": len(examples)},
        "class_counts": dict(Counter(int(value) for value in y)),
        "majority": metrics(y, majority),
        "exact_partition_rule": metrics(y, exact_partition),
        "any_partition_rule": metrics(y, any_partition),
        "oracle_oof": metrics(y, predictions),
        "folds": fold_reports,
        "ledger": [
            {
                **row,
                "features": dict(zip(FEATURE_NAMES, row["features"])),
                "probability_same": float(probability),
                "prediction": int(prediction),
            }
            for row, probability, prediction in zip(examples, probabilities, predictions)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "class_counts", "majority", "exact_partition_rule", "any_partition_rule", "oracle_oof")}, indent=2))


if __name__ == "__main__":
    main()
