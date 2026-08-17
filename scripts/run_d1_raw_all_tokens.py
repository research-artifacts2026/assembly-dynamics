#!/usr/bin/env python3
"""Deterministic D1 control: raw frozen tokens, all patches, current descriptor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from audit_oracle_coverage import video_id
from run_d1_oracle import fit_logistic, metrics, predict, product_fold
from run_d1_part_metric_probe import PartMetricRaw, correspondence_features
from run_d1_partmetric_tmlr_ablation import decomposition_features
from run_d1_patch_temporal_student import load_clip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pool-side", type=int, default=8)
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    clips, pairs = {}, []
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        metadata, product = question["metadata"], question["product"]
        fold, keys = product_fold(product, args.folds), []
        for side in ("a", "b"):
            vid = video_id(metadata[f"video_{side}"])
            paths = question[f"video_frames_{side}"]
            key = (vid, tuple(paths))
            keys.append(key)
            if key not in clips:
                patch, global_blocks = load_clip(
                    paths, data_root, args.benchmark_cache, 8, args.pool_side
                )
                clips[key] = {"patches": patch, "globals": global_blocks}
        pairs.append(
            {
                "id": question["id"],
                "product": product,
                "fold": fold,
                "left": keys[0],
                "right": keys[1],
                "target": float(bool(metadata["is_positive"])),
            }
        )

    keys = list(clips)
    index = {key: value for value, key in enumerate(keys)}
    patch = torch.stack([clips[key]["patches"] for key in keys])
    globals_ = torch.stack([clips[key]["globals"] for key in keys])
    left = torch.tensor([index[row["left"]] for row in pairs])
    right = torch.tensor([index[row["right"]] for row in pairs])
    pair_folds = np.asarray([row["fold"] for row in pairs])
    targets = np.asarray([row["target"] for row in pairs])
    global_features = np.asarray(
        PartMetricRaw.features(globals_, left, right).tolist(), dtype=np.float64
    )

    embedding = F.normalize(patch.float(), dim=-1)
    foreground = torch.ones(embedding.shape[:-1])
    current_features = np.asarray(
        [
            correspondence_features(
                embedding,
                foreground,
                int(a),
                int(b),
                embedding.shape[2],
            )
            for a, b in zip(left.tolist(), right.tolist())
        ],
        dtype=np.float64,
    )
    decomposed = [
        decomposition_features(
            embedding,
            foreground,
            patch,
            int(a),
            int(b),
            embedding.shape[2],
        )
        for a, b in zip(left.tolist(), right.tolist())
    ]
    variant_features = {
        "current": current_features,
        "hungarian_only": np.asarray(
            [row["learned_hungarian_only"] for row in decomposed], dtype=np.float64
        ),
        "nearest_only": np.asarray(
            [row["learned_nearest_only"] for row in decomposed], dtype=np.float64
        ),
        "centroid_only": np.asarray(
            [row["learned_centroid_only"] for row in decomposed], dtype=np.float64
        ),
        "no_assignment": np.asarray(
            [row["learned_no_assignment"] for row in decomposed], dtype=np.float64
        ),
    }
    predictions = {"raw": np.zeros(len(pairs))}
    for name in variant_features:
        predictions[f"part_{name}"] = np.zeros(len(pairs))
        predictions[f"fused_{name}"] = np.zeros(len(pairs))
    folds = []
    for fold in range(args.folds):
        train, test = pair_folds != fold, pair_folds == fold
        raw_classifier = fit_logistic(global_features[train], targets[train], l2=0.1)
        raw_probability = predict(raw_classifier, global_features[test])
        predictions["raw"][test] = raw_probability
        fold_scores = {"raw": metrics(targets[test], raw_probability >= 0.5)}
        for name, local_features in variant_features.items():
            fused_features = np.concatenate((global_features, local_features), axis=1)
            for head, values in (("part", local_features), ("fused", fused_features)):
                classifier = fit_logistic(values[train], targets[train], l2=0.1)
                probability = predict(classifier, values[test])
                key = f"{head}_{name}"
                predictions[key][test] = probability
                fold_scores[key] = metrics(targets[test], probability >= 0.5)
        folds.append({"fold": fold, "n": int(test.sum()), **fold_scores})

    report = {
        "protocol": {
            "name": "raw frozen DINOv2-L, all pooled tokens, current descriptor",
            "training": "fold-local logistic classifier only",
            "privileged_supervision": "none",
            "inference": "RGB-only",
            "pool_side": args.pool_side,
        },
        "coverage": {"unique_d1_clips": len(clips), "d1_pairs": len(pairs)},
        "scores": {name: metrics(targets, values >= 0.5) for name, values in predictions.items()},
        "folds": folds,
        "ledger": [
            {
                **row,
                **{
                    f"{name}_probability": float(values[index_])
                    for name, values in predictions.items()
                },
            }
            for index_, row in enumerate(pairs)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"protocol": report["protocol"], "scores": report["scores"]}, indent=2))


if __name__ == "__main__":
    main()
