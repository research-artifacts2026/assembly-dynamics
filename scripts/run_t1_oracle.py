#!/usr/bin/env python3
"""Product-disjoint T1 oracle matching video 4D states to manual 4D states."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_oracle_coverage import build_annotation_index, video_id
from run_d1_oracle import (
    atomic_parts,
    canonical_connections,
    clip_state,
    count_similarity,
    fit_logistic,
    jaccard,
    product_fold,
)


def manual_connections(manual: dict):
    return canonical_connections(
        manual.get("connections", manual.get("connnections", []))
    )


def manual_components(manual: dict) -> frozenset[tuple[str, ...]]:
    parts = set(atomic_parts(manual.get("parts", [])))
    edges = manual_connections(manual)
    parent = {part: part for part in parts}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in edges:
        left_atoms = [item for item in left.split(",") if item]
        right_atoms = [item for item in right.split(",") if item]
        parts.update(left_atoms)
        parts.update(right_atoms)
        for item in left_atoms[1:]:
            union(left_atoms[0], item)
        for item in right_atoms[1:]:
            union(right_atoms[0], item)
        if left_atoms and right_atoms:
            union(left_atoms[0], right_atoms[0])
    groups = {}
    for part in parts:
        groups.setdefault(find(part), set()).add(part)
    return frozenset(tuple(sorted(group)) for group in groups.values())


def component_merges(previous, current):
    previous_atomic = set().union(*map(set, previous)) if previous else set()
    events = set()
    for group in current - previous:
        sources = [source for source in previous if set(source) & set(group)]
        if len(sources) >= 2 and set(group) <= previous_atomic:
            events.add(group)
    return frozenset(events)


FEATURE_NAMES = [
    "part_jaccard",
    "final_partition_jaccard",
    "best_partition_jaccard",
    "manual_merge_jaccard",
    "manual_connection_delta_jaccard",
    "component_count_similarity",
    "connection_count_similarity",
    "part_count_similarity",
]


def candidate_features(video_state: dict, current: dict, previous: dict | None) -> list[float]:
    manual = current.get("manual", {})
    current_components = manual_components(manual)
    current_connections = manual_connections(manual)
    current_parts = atomic_parts(manual.get("parts", []))
    previous_manual = previous.get("manual", {}) if previous else {}
    previous_components = manual_components(previous_manual) if previous else frozenset()
    previous_connections = manual_connections(previous_manual) if previous else frozenset()
    manual_merges = component_merges(previous_components, current_components)
    manual_connection_delta = current_connections - previous_connections
    sequence = video_state.get("group_sequence", [])
    return [
        jaccard(video_state.get("last_atomic", []), current_parts),
        jaccard(video_state.get("last_groups", []), current_components),
        max([jaccard(groups, current_components) for groups in sequence], default=0.0),
        jaccard(video_state.get("merge_events", []), manual_merges),
        jaccard(video_state.get("connection_events", []), manual_connection_delta),
        count_similarity(video_state.get("last_groups", []), current_components),
        count_similarity(video_state.get("last_connections", []), current_connections),
        count_similarity(video_state.get("last_atomic", []), current_parts),
    ]


def pairwise_training_rows(questions: list[dict], feature_dim: int):
    rows, labels = [], []
    for question in questions:
        correct = next(option for option in question["options"] if option["target"] == 1)
        correct_x = np.asarray(correct["features"], dtype=np.float64)
        for option in question["options"]:
            if option["target"]:
                continue
            negative_x = np.asarray(option["features"], dtype=np.float64)
            rows.extend([correct_x - negative_x, negative_x - correct_x])
            labels.extend([1.0, 0.0])
    if not rows:
        return np.empty((0, feature_dim)), np.empty((0,))
    return np.stack(rows), np.asarray(labels)


def accuracy(rows: list[dict], prediction_key: str) -> dict:
    correct = sum(row[prediction_key] == row["answer"] for row in rows)
    return {"n": len(rows), "correct": correct, "accuracy": correct / max(1, len(rows))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    benchmark = json.loads(args.benchmark.read_text())
    annotations = json.loads(args.annotations.read_text())
    _, by_video = build_annotation_index(annotations)
    manual_by_product_step = {}
    for furniture in annotations:
        for step in furniture.get("steps", []):
            manual_by_product_step[(
                furniture.get("category"),
                furniture.get("name"),
                int(step.get("step_id", -1)),
            )] = {"manual": step.get("manual", {})}
    questions = []
    missing = Counter()
    for question in benchmark:
        if question.get("task") != "step_recognition":
            continue
        vid = video_id(question["metadata"]["video_id"])
        video_records = by_video.get(vid, [])
        state = clip_state(video_records, question["video_frames"])
        product_name = video_records[0]["name"] if video_records else None
        category = video_records[0]["category"] if video_records else question.get("category")
        options = []
        for option in question["options"]:
            step_id = int(option["step_id"])
            current = manual_by_product_step.get((category, product_name, step_id))
            previous = manual_by_product_step.get((category, product_name, step_id - 1))
            if current is None:
                missing["candidate_manual"] += 1
                features = [0.0] * len(FEATURE_NAMES)
            else:
                features = candidate_features(state, current, previous)
            options.append({
                "label": option["label"],
                "step_id": step_id,
                "manual_available": current is not None,
                "target": int(option["label"] == question["answer"]),
                "features": features,
            })
        if options and sum(option["target"] for option in options) == 1:
            questions.append({
                "id": question["id"],
                "product": question["product"],
                "answer": question["answer"],
                "fold": product_fold(question["product"], args.folds),
                "options": options,
            })

    for row in questions:
        best = max(row["options"], key=lambda option: (option["features"][2], option["features"][1]))
        row["best_partition_prediction"] = best["label"]

    fold_reports = []
    for fold in range(args.folds):
        train = [row for row in questions if row["fold"] != fold]
        test = [row for row in questions if row["fold"] == fold]
        if not test:
            continue
        train_x, train_y = pairwise_training_rows(train, len(FEATURE_NAMES))
        model = fit_logistic(train_x, train_y, l2=0.1)
        feature_weights = model["weights"][1:] / model["std"]
        for row in test:
            for option in row["options"]:
                option["score"] = float(np.asarray(option["features"]) @ feature_weights)
            row["oracle_prediction"] = max(row["options"], key=lambda option: option["score"])["label"]
        fold_reports.append({
            "fold": fold,
            "products": sorted({row["product"] for row in test}),
            **accuracy(test, "oracle_prediction"),
            "weights": dict(zip(FEATURE_NAMES, map(float, feature_weights))),
        })

    clean_questions = [
        row for row in questions
        if all(option["manual_available"] for option in row["options"])
    ]
    report = {
        "protocol": {
            "name": "T1 privileged 4D manual-video state oracle",
            "evaluation": f"{args.folds}-fold product-disjoint out-of-fold pairwise ranker",
            "video_retrieval": "video ID + timestamps only; benchmark answer step unused",
            "manual_retrieval": "candidate step metadata selects privileged manual 4D state",
            "features": FEATURE_NAMES,
            "status": "diagnostic upper bound; not comparable to RGB-only leaderboard",
        },
        "coverage": {"questions_total": 320, "questions_evaluated": len(questions)},
        "candidate_coverage": {
            "candidates_total": sum(len(row["options"]) for row in questions),
            "candidates_missing_manual": int(missing["candidate_manual"]),
        },
        "missing": dict(missing),
        "best_partition_rule": accuracy(questions, "best_partition_prediction"),
        "best_partition_rule_clean": accuracy(clean_questions, "best_partition_prediction"),
        "oracle_oof": accuracy(questions, "oracle_prediction"),
        "oracle_oof_clean": accuracy(clean_questions, "oracle_prediction"),
        "folds": fold_reports,
        "ledger": questions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "candidate_coverage", "missing", "best_partition_rule_clean", "oracle_oof_clean", "best_partition_rule", "oracle_oof")}, indent=2))


if __name__ == "__main__":
    main()
