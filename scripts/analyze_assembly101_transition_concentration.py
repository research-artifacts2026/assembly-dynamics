#!/usr/bin/env python3
"""Test whether spatially concentrated state changes favor delayed aggregation.

The concentration proxy is computed before inspecting matching outcomes. For
each adjacent-state negative pair, we compare the two coarse segments within
each fixed camera, average DINO patch tokens over time, and measure the fraction
of total patch-change energy carried by the top 10% of spatial cells. The two
camera scores are averaged. Cluster bootstrap inference resamples toy IDs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


METHODS = ("clip_global", "frame_centroid", "raw_patch_composite")


def load_feature(root: Path, clip_id: str) -> torch.Tensor:
    path = root / f"{clip_id}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    value = torch.load(path, map_location="cpu")["patches"].float()
    return F.normalize(value.mean(0), dim=-1)


def transition_proxy(
    first: torch.Tensor, second: torch.Tensor, top_fraction: float
) -> tuple[float, float]:
    if first.shape != second.shape:
        raise ValueError(f"Patch shapes differ: {first.shape} versus {second.shape}")
    change = (1.0 - (first * second).sum(-1)).clamp_min(0).numpy()
    top_k = max(1, int(math.ceil(len(change) * top_fraction)))
    total = float(change.sum())
    concentration = float(np.sort(change)[-top_k:].sum() / max(total, 1e-12))
    return concentration, float(change.mean())


def regression_slope(rows: list[dict], outcome: str) -> float:
    concentration = np.asarray([row["concentration"] for row in rows], dtype=np.float64)
    magnitude = np.asarray([row["mean_change"] for row in rows], dtype=np.float64)
    response = np.asarray([row[outcome] for row in rows], dtype=np.float64)
    concentration = (concentration - concentration.mean()) / max(concentration.std(), 1e-12)
    magnitude = (magnitude - magnitude.mean()) / max(magnitude.std(), 1e-12)
    design = np.column_stack((np.ones(len(rows)), concentration, magnitude))
    return float(np.linalg.lstsq(design, response, rcond=None)[0][1])


def clustered_interaction(
    rows: list[dict], outcome: str, repetitions: int, seed: int
) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["toy_id"]].append(row)
    toys = sorted(grouped)
    observed = regression_slope(rows, outcome)
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        sampled = generator.choice(toys, size=len(toys), replace=True)
        selected = [row for toy in sampled for row in grouped[str(toy)]]
        draws.append(regression_slope(selected, outcome))
    draws = np.asarray(draws)
    p_value = min(
        1.0,
        2.0 * min(float((draws <= 0).mean()), float((draws >= 0).mean())),
    )
    return {
        "outcome": outcome,
        "concentration_slope_per_sd": observed,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "two_sided_p": p_value,
        "covariate": "mean patch-change magnitude",
        "cluster": "toy_id",
        "repetitions": repetitions,
        "seed": seed,
    }


def quartile_summary(rows: list[dict]) -> list[dict]:
    values = np.asarray([row["concentration"] for row in rows])
    edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    bins = np.digitize(values, edges[1:-1], right=True)
    output = []
    for index in range(4):
        selected = [row for row, group in zip(rows, bins) if group == index]
        item = {
            "quartile": index + 1,
            "n": len(selected),
            "toys": len({row["toy_id"] for row in selected}),
            "concentration_mean": float(np.mean([row["concentration"] for row in selected])),
            "mean_change": float(np.mean([row["mean_change"] for row in selected])),
        }
        for method in METHODS:
            item[f"{method}_accuracy"] = float(
                np.mean([row[f"{method}_correct"] for row in selected])
            )
        item["centroid_minus_global_accuracy"] = (
            item["frame_centroid_accuracy"] - item["clip_global_accuracy"]
        )
        item["raw_minus_global_accuracy"] = (
            item["raw_patch_composite_accuracy"] - item["clip_global_accuracy"]
        )
        output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-fraction", type=float, default=0.10)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = json.loads(args.ledger.read_text(encoding="utf-8"))
    ledger = {row["id"]: row for row in report["ledger"]}
    clips = manifest["clips"]
    clip_index = {
        (clip["sequence"], clip["segment_index"], clip["view"]): clip_id
        for clip_id, clip in clips.items()
    }
    feature_cache: dict[str, torch.Tensor] = {}

    def feature(clip_id: str) -> torch.Tensor:
        if clip_id not in feature_cache:
            feature_cache[clip_id] = load_feature(args.feature_root, clip_id)
        return feature_cache[clip_id]

    rows, skipped = [], []
    for pair in manifest["pairs"]:
        if pair["target"] != 0:
            continue
        left, right = clips[pair["left"]], clips[pair["right"]]
        keys = [
            (left["sequence"], left["segment_index"], view)
            for view in manifest["protocol"]["views"]
        ] + [
            (right["sequence"], right["segment_index"], view)
            for view in manifest["protocol"]["views"]
        ]
        if any(key not in clip_index for key in keys):
            skipped.append(pair["id"])
            continue
        first_ids = [clip_index[key] for key in keys[:2]]
        second_ids = [clip_index[key] for key in keys[2:]]
        proxies = [
            transition_proxy(feature(first), feature(second), args.top_fraction)
            for first, second in zip(first_ids, second_ids)
        ]
        result = ledger[pair["id"]]
        row = {
            "id": pair["id"],
            "toy_id": pair["toy_id"],
            "concentration": float(np.mean([value[0] for value in proxies])),
            "mean_change": float(np.mean([value[1] for value in proxies])),
        }
        for method in METHODS:
            probability = float(result[f"{method}_probability"])
            row[f"{method}_probability"] = probability
            row[f"{method}_correct"] = float(probability < 0.5)
        row["centroid_minus_global_correct"] = (
            row["frame_centroid_correct"] - row["clip_global_correct"]
        )
        row["raw_minus_global_correct"] = (
            row["raw_patch_composite_correct"] - row["clip_global_correct"]
        )
        row["raw_minus_centroid_correct"] = (
            row["raw_patch_composite_correct"] - row["frame_centroid_correct"]
        )
        row["centroid_minus_global_margin"] = (
            row["clip_global_probability"] - row["frame_centroid_probability"]
        )
        row["raw_minus_global_margin"] = (
            row["clip_global_probability"] - row["raw_patch_composite_probability"]
        )
        rows.append(row)

    outcomes = [
        "centroid_minus_global_correct",
        "raw_minus_global_correct",
        "raw_minus_centroid_correct",
        "centroid_minus_global_margin",
        "raw_minus_global_margin",
    ]
    interactions = [
        clustered_interaction(rows, outcome, args.bootstrap, args.seed + index)
        for index, outcome in enumerate(outcomes)
    ]
    output = {
        "schema_version": "assembly101-transition-concentration-v1",
        "predefined_primary_test": "centroid_minus_global_correct",
        "proxy": {
            "name": "same-view DINO patch-change concentration",
            "definition": "mean across two fixed cameras of top-10%-cell change energy divided by total change energy",
            "top_fraction": args.top_fraction,
            "temporal_reduction": "mean patch token within each coarse segment",
            "scope": "adjacent-state negative questions only",
        },
        "coverage": {
            "eligible_negative_pairs": sum(row["target"] == 0 for row in manifest["pairs"]),
            "analyzed_pairs": len(rows),
            "skipped_missing_same_view_counterpart": len(skipped),
            "toys": len({row["toy_id"] for row in rows}),
        },
        "interactions": interactions,
        "quartiles": quartile_summary(rows),
        "skipped_ids": skipped,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: output[key] for key in ("coverage", "interactions", "quartiles")}, indent=2))


if __name__ == "__main__":
    main()
