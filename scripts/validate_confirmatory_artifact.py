#!/usr/bin/env python3
"""Validate the frozen confirmatory manifests, inputs, and result coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_summary(manifest: dict) -> dict:
    folds: dict[str, set[int]] = defaultdict(set)
    for row in manifest["pairs"]:
        folds[row["toy_id"]].add(int(row["fold"]))
    assert all(len(values) == 1 for values in folds.values())
    balance = Counter(int(row["target"]) for row in manifest["pairs"])
    return {
        "toys": len(folds),
        "videos": len(manifest["videos"]),
        "clips": len(manifest["clips"]),
        "pairs": len(manifest["pairs"]),
        "class_balance": {str(key): value for key, value in sorted(balance.items())},
        "toy_disjoint_folds": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-manifest", type=Path, required=True)
    parser.add_argument("--confirmatory-manifest", type=Path, required=True)
    parser.add_argument("--partmetric-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--clip-result", type=Path, required=True)
    parser.add_argument("--a101-result", type=Path, required=True)
    parser.add_argument("--partmetric-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    initial = load(args.initial_manifest)
    confirmatory = load(args.confirmatory_manifest)
    partmetric = load(args.partmetric_manifest)
    clip_result = load(args.clip_result)
    a101_result = load(args.a101_result)
    partmetric_result = load(args.partmetric_result)

    initial_toys = set(initial["selection"]["selected_toys"])
    confirmatory_toys = set(confirmatory["selection"]["selected_toys"])
    assert not initial_toys.intersection(confirmatory_toys)
    confirmatory_summary = manifest_summary(confirmatory)
    partmetric_summary = manifest_summary(partmetric)
    assert confirmatory_summary == {
        "toys": 38,
        "videos": 76,
        "clips": 760,
        "pairs": 700,
        "class_balance": {"0": 350, "1": 350},
        "toy_disjoint_folds": True,
    }
    assert partmetric_summary["toys"] == 37
    assert partmetric_summary["pairs"] == 680
    assert partmetric_summary["class_balance"] == {"0": 340, "1": 340}

    bad_videos = []
    for row in confirmatory["videos"]:
        path = args.data_root / row["path"]
        actual = path.stat().st_size if path.is_file() else None
        if actual != int(row["bytes"]):
            bad_videos.append(
                {"path": row["path"], "expected": int(row["bytes"]), "actual": actual}
            )
    assert not bad_videos
    missing_features = [
        clip_id
        for clip_id in confirmatory["clips"]
        if not (args.feature_root / f"{clip_id}.pt").is_file()
    ]
    assert not missing_features

    assert clip_result["protocol"]["questions"] == 350
    assert clip_result["protocol"]["backbone"].startswith(
        "openai/clip-vit-large-patch14-336@"
    )
    assert all(row["n"] == 350 for row in clip_result["scores"].values())
    assert a101_result["coverage"] == {
        "toys": 38,
        "videos": 76,
        "clips": 760,
        "pairs": 700,
    }
    assert all(row["n"] == 700 for row in a101_result["scores"].values())
    assert partmetric_result["coverage"]["clips"] == 740
    assert partmetric_result["coverage"]["pairs"] == 680
    assert partmetric_result["scores"]["raw_patch_composite"]["n"] == 680
    assert partmetric_result["scores"]["partmetric_a101_ensemble"]["n"] == 680

    report = {
        "status": "passed",
        "initial_confirmatory_toy_overlap": [],
        "confirmatory_manifest": confirmatory_summary,
        "partmetric_manifest": partmetric_summary,
        "video_size_mismatches": bad_videos,
        "missing_features": missing_features,
        "result_coverage": {
            "clip_high_resolution_d1": 350,
            "assembly101_confirmatory": 700,
            "assembly101_partmetric_eligible": 680,
        },
        "sha256": {
            "initial_manifest": sha256(args.initial_manifest),
            "confirmatory_manifest": sha256(args.confirmatory_manifest),
            "partmetric_manifest": sha256(args.partmetric_manifest),
            "clip_result": sha256(args.clip_result),
            "a101_result": sha256(args.a101_result),
            "partmetric_result": sha256(args.partmetric_result),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
