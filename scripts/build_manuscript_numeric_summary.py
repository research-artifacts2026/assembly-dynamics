#!/usr/bin/env python3
"""Rebuild the compact manuscript-number audit from immutable result ledgers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from statistics import fmean, pstdev


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "audit" / "manuscript_numeric_summary.json"

SOURCES = {
    "config": "results/audit/method_configuration.json",
    "d1": "results/audit/d1_temporal_controls_summary.json",
    "d1_large_raw": "results/ledgers/d1_raw_all_tokens_dinov2_large.json",
    "d1_base_raw": "results/ledgers/d1_raw_all_tokens_dinov2_base.json",
    "d1_ablation_53": "results/ledgers/d1_partmetric_tmlr_ablation_seed53.json",
    "d1_ablation_54": "results/ledgers/d1_partmetric_tmlr_ablation_seed54.json",
    "d1_ablation_55": "results/ledgers/d1_partmetric_tmlr_ablation_seed55.json",
    "d1_part_53": "results/ledgers/d1_part_metric_available94_seed53.json",
    "d1_part_54": "results/ledgers/d1_part_metric_available94_seed54.json",
    "d1_part_55": "results/ledgers/d1_part_metric_available94_seed55.json",
    "t1": "results/audit/part_correspondence_full.json",
    "t1_raw": "results/ledgers/t1_raw_patchset_controls.json",
    "t1_part_53": "results/ledgers/t1_part_metric_available94_seed53.json",
    "t1_part_54": "results/ledgers/t1_part_metric_available94_seed54.json",
    "t1_part_55": "results/ledgers/t1_part_metric_available94_seed55.json",
    "t1_soft": "results/ledgers/t1_soft_part_transport_available94_seed53.json",
    "assembly_initial": "results/audit/assembly101_partmetric_a101_summary.json",
    "assembly_confirm_dino": "results/confirmatory/assembly101_confirmatory_dino_38toys_700.json",
    "assembly_confirm_part": "results/confirmatory/assembly101_confirmatory_partmetric_37toys_680.json",
    "clip_b32": "protocol/clip_b32_manifest.json",
    "clip_l14": "protocol/clip_l14_manifest.json",
    "clip_l14_controls": "results/confirmatory/clip_l14_336_d1_temporal_controls.json",
}


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def paper_percent(value: float) -> float:
    return round(float(value) * 100.0 + 1e-12, 2)


def prediction(probability: float) -> int:
    return int(float(probability) >= 0.5)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def differences_by_product(rows: list[dict], left: str, right: str) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for row in rows:
        target = int(row["target"])
        difference = int(prediction(row[left]) == target) - int(prediction(row[right]) == target)
        grouped.setdefault(row["product"], []).append(difference)
    return grouped


def cluster_bootstrap(
    grouped_by_seed: list[dict[str, list[int]]], repetitions: int, seed: int
) -> dict[str, object]:
    products = sorted(grouped_by_seed[0])
    if any(sorted(grouped) != products for grouped in grouped_by_seed):
        raise ValueError("Product sets differ across seed ledgers")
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
    return {
        "estimate_percent": paper_percent(point),
        "ci95_percent": [
            paper_percent(percentile(estimates, 0.025)),
            paper_percent(percentile(estimates, 0.975)),
        ],
        "products": len(products),
        "seed_repeats": len(grouped_by_seed),
        "repetitions": repetitions,
        "bootstrap_seed": seed,
    }


def summarize_seed_scores(payloads: list[dict], names: list[str]) -> dict[str, dict[str, object]]:
    summary = {}
    for name in names:
        values = [float(payload["scores"][name]["accuracy"]) for payload in payloads]
        summary[name] = {
            "values": values,
            "mean_percent": paper_percent(fmean(values)),
            "population_sd_percent": paper_percent(pstdev(values)),
        }
    return summary


def main() -> None:
    data = {name: load(path) for name, path in SOURCES.items()}
    config = data["config"]
    d1 = data["d1"]
    initial = data["assembly_initial"]
    confirm_dino = data["assembly_confirm_dino"]
    confirm_part = data["assembly_confirm_part"]
    t1 = data["t1"]
    t1_raw = data["t1_raw"]
    clip_b32 = data["clip_b32"]
    clip_l14 = data["clip_l14"]
    clip_l14_controls = data["clip_l14_controls"]
    ablations = [data[f"d1_ablation_{seed}"] for seed in (53, 54, 55)]

    ablation_names = [
        "part_raw_current_same_foreground",
        "fused_raw_current_same_foreground",
        "part_learned_current_all_tokens",
        "fused_learned_current_all_tokens",
        "part_learned_current",
        "fused_learned_current",
        "part_learned_hungarian_only",
        "fused_learned_hungarian_only",
        "part_learned_nearest_only",
        "fused_learned_nearest_only",
        "part_learned_centroid_only",
        "fused_learned_centroid_only",
        "part_learned_no_assignment",
        "fused_learned_no_assignment",
        "fused_labels_010pct",
        "fused_labels_025pct",
        "fused_labels_050pct",
        "fused_labels_100pct",
    ]
    ablation_summary = summarize_seed_scores(ablations, ablation_names)

    learned_groups = [
        differences_by_product(
            payload["ledger"],
            "fused_learned_current_probability",
            "fused_learned_no_assignment_probability",
        )
        for payload in ablations
    ]
    raw_groups = [
        differences_by_product(
            data["d1_large_raw"]["ledger"],
            "fused_hungarian_only_probability",
            "fused_no_assignment_probability",
        )
    ]

    original_by_seed = {
        seed: {row["id"]: row["fused_probability"] for row in data[f"d1_part_{seed}"]["ledger"]}
        for seed in (53, 54, 55)
    }
    max_probability_discrepancy = max(
        abs(row["fused_learned_current_probability"] - original_by_seed[seed][row["id"]])
        for seed, payload in zip((53, 54, 55), ablations)
        for row in payload["ledger"]
    )

    for source in t1["source_files"]:
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError(f"PartMetric ledger hash mismatch: {source['path']}")

    t1_per_seed = []
    for seed in (53, 54, 55):
        rows = data[f"t1_part_{seed}"]["ledger"]
        accuracy = {
            branch: fmean(row[f"{branch}_prediction"] == row["answer"] for row in rows)
            for branch in ("raw", "part", "fused")
        }
        t1_per_seed.append({
            "seed": seed,
            **accuracy,
            "fused_delta_vs_raw": accuracy["fused"] - accuracy["raw"],
        })
    soft_accuracy = fmean(row["prediction"] == row["answer"] for row in data["t1_soft"]["ledger"])
    if t1_per_seed != t1["t1"]["per_seed"] or soft_accuracy != t1["t1"]["soft_transport_negative_control"]:
        raise ValueError("T1 predictions disagree with the archived PartMetric audit")

    t1_fused = fmean(row["fused"] for row in t1_per_seed)
    t1_centroid = float(t1_raw["scores"]["frame_centroid"]["accuracy"])
    t1_global = fmean(row["raw"] for row in t1_per_seed)
    t1_raw_composite = float(t1_raw["scores"]["raw_composite"]["accuracy"])

    output = {
        "schema_version": "manuscript-numeric-summary-v1",
        "source_sha256": {path: sha256(path) for path in SOURCES.values()},
        "configuration": {
            "binary_classes": 2,
            "t1_classes": 4,
            "views_per_toy": 2,
            "folds": int(config["folds"]),
            "frames_per_clip": int(confirm_dino["protocol"]["frames_per_clip"]),
            "dino_spatial_pool_side": int(config["spatial_pool_side"]),
            "dino_retained_tokens": int(config["spatial_pool_side"]) ** 2,
            "label_fractions_percent": [
                round(100.0 * float(value)) for value in ablations[0]["protocol"]["fractions"]
            ],
            "seeds": list(config["d1_seeds"]),
            "clip_b32_patch_size": 32,
            "clip_b32_native_grid_side": int(clip_b32["native_patch_grid"][0]),
            "clip_l14_patch_size": int(clip_l14["patch_size"]),
            "clip_l14_image_size": int(clip_l14["image_size"]),
            "clip_l14_pooled_grid_side": int(str(clip_l14_controls["protocol"]["patch_grid"]).split("x")[0]),
            "clip_l14_native_grid_side": int(clip_l14["native_patch_grid"][0]),
        },
        "assembly101": {
            "initial": {
                "toys": int(initial["protocol"]["toys"]),
                "source_videos": int(initial["protocol"]["toys"]) * 2,
                "clips": int(initial["coverage"]["clips"]),
                "sampled_frames": int(initial["coverage"]["sampled_frames"]),
                "privileged_frames": int(initial["coverage"]["privileged_frames"]),
                "active_nouns": int(initial["coverage"]["active_nouns"]),
                "clip_interval_percent": [20, 80],
            },
            "confirmation": {
                "toys": int(confirm_dino["coverage"]["toys"]),
                "videos": int(confirm_dino["coverage"]["videos"]),
                "clips": int(confirm_dino["coverage"]["clips"]),
                "pairs": int(confirm_dino["coverage"]["pairs"]),
                "clip_global_percent": paper_percent(confirm_dino["scores"]["clip_global"]["accuracy"]),
                "frame_centroid_percent": paper_percent(confirm_dino["scores"]["frame_centroid"]["accuracy"]),
                "raw_patch_percent": paper_percent(confirm_dino["scores"]["raw_patch_composite"]["accuracy"]),
            },
            "confirmation_partmetric": {
                "toys": 37,
                "pairs": int(confirm_part["coverage"]["pairs"]),
                "privileged_frames": int(confirm_part["coverage"]["privileged_frames"]),
                "active_nouns": int(confirm_part["coverage"]["active_nouns"]),
                "raw_patch_percent": paper_percent(confirm_part["scores"]["raw_patch_composite"]["accuracy"]),
                "mean_percent": paper_percent(confirm_part["scores"]["partmetric_a101_mean_accuracy"]),
                "population_sd_percent": paper_percent(confirm_part["scores"]["partmetric_a101_population_sd"]),
            },
        },
        "d1": {
            "large_percent": d1["accuracy_percent"]["dinov2_large"],
            "base_percent": d1["accuracy_percent"]["dinov2_base"],
            "large_paper_percent": {
                name: round(float(value) + 1e-12, 2)
                for name, value in d1["accuracy_percent"]["dinov2_large"].items()
            },
            "base_paper_percent": {
                name: round(float(value) + 1e-12, 2)
                for name, value in d1["accuracy_percent"]["dinov2_base"].items()
            },
            "large_raw_part_percent": paper_percent(data["d1_large_raw"]["scores"]["part_current"]["accuracy"]),
            "large_raw_fused_percent": paper_percent(data["d1_large_raw"]["scores"]["fused_current"]["accuracy"]),
            "base_raw_fused_percent": paper_percent(data["d1_base_raw"]["scores"]["fused_current"]["accuracy"]),
            "base_raw_nearest_percent": paper_percent(data["d1_base_raw"]["scores"]["fused_nearest_only"]["accuracy"]),
            "ablations": ablation_summary,
            "learned_composite_minus_no_assignment": cluster_bootstrap(
                learned_groups, repetitions=20000, seed=20260811
            ),
            "raw_hungarian_minus_no_assignment": cluster_bootstrap(
                raw_groups, repetitions=20000, seed=20260812
            ),
            "maximum_probability_discrepancy": max_probability_discrepancy,
        },
        "t1": {
            "per_seed": t1_per_seed,
            "soft_transport_percent": paper_percent(soft_accuracy),
            "per_seed_percent": [
                {
                    "seed": int(row["seed"]),
                    "global": paper_percent(row["raw"]),
                    "part": paper_percent(row["part"]),
                    "fused": paper_percent(row["fused"]),
                    "fused_delta": paper_percent(row["fused_delta_vs_raw"]),
                }
                for row in t1_per_seed
            ],
            "part_mean_percent": paper_percent(fmean(row["part"] for row in t1_per_seed)),
            "part_population_sd_percent": paper_percent(pstdev(row["part"] for row in t1_per_seed)),
            "fused_mean_percent": paper_percent(t1_fused),
            "fused_population_sd_percent": paper_percent(pstdev(row["fused"] for row in t1_per_seed)),
            "fused_delta_mean_percent": paper_percent(
                fmean(row["fused_delta_vs_raw"] for row in t1_per_seed)
            ),
            "frame_centroid_minus_global_percent": paper_percent(t1_centroid - t1_global),
            "fused_minus_raw_patch_percent": paper_percent(t1_fused - t1_raw_composite),
            "fused_minus_frame_centroid_percent": paper_percent(t1_fused - t1_centroid),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
