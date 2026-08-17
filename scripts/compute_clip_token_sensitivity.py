#!/usr/bin/env python3
"""Summarize CLIP-B/32 D1 sensitivity to patch-token definition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compute_representation_ladder_contrasts import (
    difference_by_product,
    holm_adjust,
    prediction,
    summarize_contrast,
)


METHODS = {
    "global": "raw_probability",
    "frame_centroid": "fused_centroid_only_probability",
    "raw_composite": "fused_current_probability",
    "raw_hungarian": "fused_hungarian_only_probability",
    "raw_nearest": "fused_nearest_only_probability",
    "raw_no_assignment": "fused_no_assignment_probability",
}


def score(rows: list[dict], key: str) -> dict:
    correct = sum(prediction(row[key]) == int(row["target"]) for row in rows)
    return {"n": len(rows), "correct": correct, "accuracy": correct / len(rows)}


def metadata(rows: list[dict]) -> dict[str, tuple[str, int, int]]:
    return {
        row["id"]: (row["product"], int(row["target"]), int(row["fold"]))
        for row in rows
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preln-projected", type=Path, required=True)
    parser.add_argument("--postln-projected", type=Path, required=True)
    parser.add_argument("--postln-hidden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260831)
    args = parser.parse_args()

    paths = {
        "preln_projected": args.preln_projected,
        "postln_projected": args.postln_projected,
        "postln_hidden": args.postln_hidden,
    }
    payloads = {name: json.loads(path.read_text()) for name, path in paths.items()}
    rows = {name: payload["ledger"] for name, payload in payloads.items()}
    reference = metadata(rows["preln_projected"])
    for name, variant_rows in rows.items():
        if metadata(variant_rows) != reference:
            raise ValueError(f"D1 ledger mismatch for {name}")

    scores = {
        name: {method: score(variant_rows, key) for method, key in METHODS.items()}
        for name, variant_rows in rows.items()
    }
    contrasts = []
    for index, (name, variant_rows) in enumerate(rows.items()):
        centroid, _ = difference_by_product(
            variant_rows, "fused_centroid_only_probability", "raw_probability"
        )
        composite, _ = difference_by_product(
            variant_rows, "fused_current_probability", "fused_centroid_only_probability"
        )
        contrasts.append(
            summarize_contrast(
                f"{name}:frame_centroid_minus_global",
                [centroid],
                args.repetitions,
                args.seed + 2 * index,
            )
        )
        contrasts.append(
            summarize_contrast(
                f"{name}:raw_composite_minus_frame_centroid",
                [composite],
                args.repetitions,
                args.seed + 2 * index + 1,
            )
        )
    holm_adjust(contrasts)

    report = {
        "schema_version": "clip-b32-token-sensitivity-v1",
        "model": "openai/clip-vit-base-patch32",
        "protocol": {
            "questions": len(reference),
            "products": len({value[0] for value in reference.values()}),
            "folds": 5,
            "training": "fold-local logistic classifier only",
            "bootstrap_family": "six planned token-definition contrasts",
            "bootstrap_repetitions": args.repetitions,
        },
        "definitions": {
            "preln_projected": "normalize(visual_projection(last_hidden_state_patch))",
            "postln_projected": "normalize(visual_projection(post_layernorm(last_hidden_state_patch)))",
            "postln_hidden": "normalize(post_layernorm(last_hidden_state_patch))",
        },
        "scores": scores,
        "contrasts": contrasts,
        "source_ledgers": {name: str(path) for name, path in paths.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
