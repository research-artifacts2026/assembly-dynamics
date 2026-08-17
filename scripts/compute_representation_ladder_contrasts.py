#!/usr/bin/env python3
"""Compute the three representation-ladder contrasts from immutable ledgers."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def prediction(probability: float) -> int:
    return int(float(probability) >= 0.5)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_rows(left_rows: list[dict], right_rows: list[dict]) -> list[dict]:
    right = {row["id"]: row for row in right_rows}
    if set(right) != {row["id"] for row in left_rows}:
        raise ValueError("Ledger question IDs do not match")
    paired = []
    for left in left_rows:
        other = right[left["id"]]
        if left["product"] != other["product"] or int(left["target"]) != int(other["target"]):
            raise ValueError(f"Ledger mismatch for {left['id']}")
        paired.append({"left": left, "right": other})
    return paired


def difference_by_product(
    rows: list[dict], left_key: str, right_key: str
) -> tuple[dict[str, list[int]], float]:
    grouped: dict[str, list[int]] = {}
    all_differences = []
    for row in rows:
        target = int(row["target"])
        difference = int(prediction(row[left_key]) == target) - int(prediction(row[right_key]) == target)
        grouped.setdefault(row["product"], []).append(difference)
        all_differences.append(difference)
    return grouped, sum(all_differences) / len(all_differences)


def bootstrap_grouped(
    grouped_by_seed: list[dict[str, list[int]]], repetitions: int, seed: int
) -> tuple[list[float], float]:
    products = sorted(grouped_by_seed[0])
    if any(sorted(grouped) != products for grouped in grouped_by_seed):
        raise ValueError("Product sets differ across seeds")
    generator = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sampled_seeds = [generator.randrange(len(grouped_by_seed)) for _ in grouped_by_seed]
        sampled_products = [generator.choice(products) for _ in products]
        numerator = denominator = 0
        for seed_index in sampled_seeds:
            grouped = grouped_by_seed[seed_index]
            for product in sampled_products:
                values = grouped[product]
                numerator += sum(values)
                denominator += len(values)
        estimates.append(numerator / denominator)
    point = sum(sum(values) for grouped in grouped_by_seed for values in grouped.values()) / sum(
        len(values) for grouped in grouped_by_seed for values in grouped.values()
    )
    return estimates, point


def summarize_contrast(
    name: str,
    grouped_by_seed: list[dict[str, list[int]]],
    repetitions: int,
    seed: int,
) -> dict:
    estimates, point = bootstrap_grouped(grouped_by_seed, repetitions, seed)
    lower = (sum(value <= 0 for value in estimates) + 1) / (repetitions + 1)
    upper = (sum(value >= 0 for value in estimates) + 1) / (repetitions + 1)
    product_means = {
        product: sum(
            sum(grouped[product]) / len(grouped[product]) for grouped in grouped_by_seed
        ) / len(grouped_by_seed)
        for product in grouped_by_seed[0]
    }
    return {
        "name": name,
        "mean_difference": point,
        "ci95": [percentile(estimates, 0.025), percentile(estimates, 0.975)],
        "nominal_p": min(1.0, 2.0 * min(lower, upper)),
        "product_win_tie_loss": {
            "win": sum(value > 0 for value in product_means.values()),
            "tie": sum(value == 0 for value in product_means.values()),
            "loss": sum(value < 0 for value in product_means.values()),
        },
        "products": len(product_means),
        "seed_repeats": len(grouped_by_seed),
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
    }


def holm_adjust(contrasts: list[dict]) -> None:
    ordered = sorted(enumerate(contrasts), key=lambda item: item[1]["nominal_p"])
    running = 0.0
    total = len(ordered)
    for rank, (index, contrast) in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * contrast["nominal_p"])
        running = max(running, adjusted)
        contrasts[index]["holm_p"] = running


def question_accuracy(rows: list[dict], prediction_key: str, ids: set[str] | None = None) -> dict:
    selected = rows if ids is None else [row for row in rows if row["id"] in ids]
    correct = sum(row[prediction_key] == row["answer"] for row in selected)
    return {"n": len(selected), "correct": correct, "accuracy": correct / max(1, len(selected))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d1-raw", type=Path, required=True)
    parser.add_argument("--d1-partmetric", type=Path, nargs=3, required=True)
    parser.add_argument("--t1-raw", type=Path, required=True)
    parser.add_argument("--t1-partmetric", type=Path, required=True)
    parser.add_argument("--t1-soft", type=Path, required=True)
    parser.add_argument("--t1-oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    d1_raw = json.loads(args.d1_raw.read_text())
    d1_part = [json.loads(path.read_text()) for path in args.d1_partmetric]
    raw_rows = d1_raw["ledger"]
    c1, _ = difference_by_product(raw_rows, "fused_centroid_only_probability", "raw_probability")
    c2, _ = difference_by_product(raw_rows, "fused_current_probability", "fused_centroid_only_probability")
    c3_grouped = []
    for payload in d1_part:
        pairs = paired_rows(payload["ledger"], raw_rows)
        converted = []
        for pair in pairs:
            converted.append(
                {
                    "id": pair["left"]["id"],
                    "product": pair["left"]["product"],
                    "target": pair["left"]["target"],
                    "partmetric_probability": pair["left"]["fused_probability"],
                    "raw_composite_probability": pair["right"]["fused_current_probability"],
                }
            )
        grouped, _ = difference_by_product(
            converted, "partmetric_probability", "raw_composite_probability"
        )
        c3_grouped.append(grouped)

    contrasts = [
        summarize_contrast(
            "frame_centroid_minus_clip_global", [c1], args.repetitions, args.seed
        ),
        summarize_contrast(
            "raw_composite_minus_frame_centroid", [c2], args.repetitions, args.seed + 1
        ),
        summarize_contrast(
            "partmetric_minus_raw_composite", c3_grouped, args.repetitions, args.seed + 2
        ),
    ]
    holm_adjust(contrasts)

    t1_raw = json.loads(args.t1_raw.read_text())
    t1_part = json.loads(args.t1_partmetric.read_text())
    t1_soft = json.loads(args.t1_soft.read_text())
    t1_oracle = json.loads(args.t1_oracle.read_text())
    clean_ids = {
        row["id"]
        for row in t1_oracle["ledger"]
        if all(option["manual_available"] for option in row["options"])
    }
    if len(clean_ids) != 307:
        raise ValueError(f"Expected 307 clean T1 questions, found {len(clean_ids)}")

    method_rows = [
        ("global", t1_raw["ledger"], "global_prediction"),
        ("frame_centroid", t1_raw["ledger"], "frame_centroid_prediction"),
        ("raw_nearest", t1_raw["ledger"], "raw_nearest_prediction"),
        ("raw_hungarian", t1_raw["ledger"], "raw_hungarian_prediction"),
        ("raw_no_assignment", t1_raw["ledger"], "raw_no_assignment_prediction"),
        ("raw_composite", t1_raw["ledger"], "raw_composite_prediction"),
        ("partmetric", t1_part["ledger"], "fused_prediction"),
        ("soft_adapter", t1_soft["ledger"], "prediction"),
        ("structured_privileged_baseline", t1_oracle["ledger"], "oracle_prediction"),
    ]
    t1_table = {}
    for name, rows, key in method_rows:
        t1_table[name] = {
            "all_320": question_accuracy(rows, key),
            "clean_307": question_accuracy(rows, key, clean_ids),
        }

    report = {
        "schema_version": "representation-ladder-contrasts-v1",
        "d1_contrasts": contrasts,
        "t1_comparable_ledgers": t1_table,
        "t1_clean_question_ids": sorted(clean_ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"d1_contrasts": contrasts, "t1_comparable_ledgers": t1_table}, indent=2))


if __name__ == "__main__":
    main()
