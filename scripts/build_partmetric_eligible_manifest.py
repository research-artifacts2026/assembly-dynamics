#!/usr/bin/env python3
"""Derive an outcome-blind PartMetric subset with official hand-box coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical_sequence(value: str) -> str:
    for prefix in ("assembly_", "disassembly_"):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(pair_id: str) -> str:
    value = f"assembly101-partmetric-coverage-v1|{pair_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def official_hand_box_sequences() -> set[str]:
    from huggingface_hub import HfFolder, hf_hub_url
    from remotezip import RemoteZip

    token = HfFolder.get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = hf_hub_url(
        "cvml-nus/assembly101", "AssemblyPoses.zip", repo_type="dataset"
    )
    prefix = "assembly101_camera_and_hand_poses/hand_bboxes/"
    with RemoteZip(url, headers=headers) as archive:
        return {
            Path(name).stem
            for name in archive.namelist()
            if name.startswith(prefix) and name.endswith(".json")
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    available = official_hand_box_sequences()
    clip_sequences = {
        clip_id: canonical_sequence(clip["sequence"])
        for clip_id, clip in manifest["clips"].items()
    }
    selected_sequences = sorted(set(clip_sequences.values()))
    missing_sequences = sorted(set(selected_sequences) - available)

    eligible_pairs = [
        row
        for row in manifest["pairs"]
        if clip_sequences[row["left"]] in available
        and clip_sequences[row["right"]] in available
    ]
    by_target = {
        target: sorted(
            (row for row in eligible_pairs if int(row["target"]) == target),
            key=lambda row: stable_rank(row["id"]),
        )
        for target in (0, 1)
    }
    per_class = min(len(by_target[0]), len(by_target[1]))
    pairs = sorted(
        by_target[0][:per_class] + by_target[1][:per_class],
        key=lambda row: row["id"],
    )
    retained_clip_ids = sorted(
        {row["left"] for row in pairs} | {row["right"] for row in pairs}
    )
    clips = {clip_id: manifest["clips"][clip_id] for clip_id in retained_clip_ids}
    retained_videos = {clip["video"] for clip in clips.values()}
    videos = [row for row in manifest["videos"] if row["path"] in retained_videos]
    retained_toys = sorted({row["toy_id"] for row in pairs})
    retained_sequences = sorted({row["sequence"] for row in clips.values()})

    selection = dict(manifest["selection"])
    selection["selected_toys"] = retained_toys
    selection["selected_sequences"] = retained_sequences
    selection["fold_map"] = {
        key: value
        for key, value in selection["fold_map"].items()
        if key in retained_toys
    }
    selection["official_splits"] = {
        key: value
        for key, value in selection["official_splits"].items()
        if key in retained_sequences
    }
    selection["outcome_blinding"] = (
        "derived from official annotation-file availability before PartMetric training"
    )
    selection["partmetric_eligibility"] = {
        "parent_manifest": str(args.manifest),
        "parent_manifest_sha256": file_sha256(args.manifest),
        "criterion": "both clips have an official AssemblyPoses hand-box JSON",
        "balancing": (
            "within eligible pairs, retain the same number per class by a fixed "
            "SHA256 rank over pair IDs"
        ),
        "ranking_tag": "assembly101-partmetric-coverage-v1",
        "available_sequences": len(selected_sequences) - len(missing_sequences),
        "missing_sequences": missing_sequences,
        "pairs_before_balancing": len(eligible_pairs),
        "pairs_after_balancing": len(pairs),
        "pairs_per_class": per_class,
    }

    derived = dict(manifest)
    derived["clips"] = clips
    derived["pairs"] = pairs
    derived["selection"] = selection
    derived["videos"] = videos
    derived["protocol"] = dict(manifest["protocol"])
    derived["protocol"]["partmetric_subset"] = (
        "official-hand-box-eligible, deterministically class-balanced"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "toys": len(retained_toys),
                "videos": len(videos),
                "clips": len(clips),
                "pairs": len(pairs),
                "pairs_per_class": per_class,
                "missing_sequences": missing_sequences,
                "sha256": file_sha256(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
