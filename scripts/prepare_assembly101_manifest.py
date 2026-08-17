#!/usr/bin/env python3
"""Build a fixed, toy-disjoint Assembly101 cross-view replication manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi


REPO_ID = "cvml-nus/assembly101"
VIEW_A = "C10095_rgb"
VIEW_B = "C10119_rgb"
TOY_PATTERN = re.compile(r"action_both_\d+-([^_]+)_")


def parse_segments(path: Path) -> list[dict]:
    segments = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) < 3 or not fields[0] or not fields[1]:
            continue
        start, end = int(fields[0]), int(fields[1])
        if end <= start:
            continue
        segments.append(
            {
                "index": index,
                "start_frame_30fps": start,
                "end_frame_30fps": end,
                "duration_seconds": (end - start) / 30.0,
                "action": fields[2],
            }
        )
    return segments


def official_split_map(coarse_root: Path) -> dict[str, str]:
    mapping = {}
    split_root = coarse_root / "coarse_splits"
    for split in ("train", "val", "test"):
        path = split_root / f"{split}_coarse_assembly.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            sequence = line.split("\t", 1)[0].strip()
            if sequence:
                mapping[Path(sequence).stem] = split
    return mapping


def available_views(coarse_root: Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for line in (coarse_root / "coarse_seq_views.txt").read_text(encoding="utf-8").splitlines():
        value = line.strip().replace("\\", "/")
        if not value or "/" not in value:
            continue
        sequence, filename = value.split("/", 1)
        mapping[sequence].add(Path(filename).stem)
    return mapping


def path_sizes(paths: list[str]) -> dict[str, int]:
    api = HfApi()
    sizes = {}
    for start in range(0, len(paths), 100):
        batch = paths[start : start + 100]
        for info in api.get_paths_info(REPO_ID, batch, repo_type="dataset", token=True):
            sizes[info.path] = int(info.size or 0)
    return sizes


def round_robin_take(rows: list[dict], count: int) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["toy_id"]].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: row["id"])
    selected = []
    toy_ids = sorted(grouped)
    cursor = 0
    while len(selected) < count:
        added = False
        for toy_id in toy_ids:
            if cursor < len(grouped[toy_id]):
                selected.append(grouped[toy_id][cursor])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        cursor += 1
    if len(selected) != count:
        raise RuntimeError(f"Only {len(selected)} examples available; requested {count}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=700)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-toys", type=int, default=30)
    parser.add_argument("--budget-gb", type=float, default=48.0)
    parser.add_argument("--min-segment-seconds", type=float, default=2.0)
    parser.add_argument("--max-segments-per-sequence", type=int, default=16)
    args = parser.parse_args()

    coarse_root = args.annotations / "coarse-annotations"
    views = available_views(coarse_root)
    splits = official_split_map(coarse_root)
    candidates = []
    for label_path in sorted((coarse_root / "coarse_labels").glob("assembly_*.txt")):
        sequence = label_path.stem
        match = TOY_PATTERN.search(sequence)
        if not match or not {VIEW_A, VIEW_B}.issubset(views.get(sequence, set())):
            continue
        eligible = [
            row for row in parse_segments(label_path)
            if row["duration_seconds"] >= args.min_segment_seconds
        ]
        if len(eligible) < 6:
            continue
        if len(eligible) > args.max_segments_per_sequence:
            indices = np.linspace(0, len(eligible) - 1, args.max_segments_per_sequence)
            eligible = [eligible[int(round(index))] for index in indices]
        recording = sequence.removeprefix("assembly_")
        candidates.append(
            {
                "sequence": sequence,
                "toy_id": match.group(1),
                "official_split": splits.get(sequence, "unknown"),
                "segments": eligible,
                "video_a": f"recordings/{recording}/{VIEW_A}.mp4",
                "video_b": f"recordings/{recording}/{VIEW_B}.mp4",
            }
        )

    sizes = path_sizes(sorted({row[key] for row in candidates for key in ("video_a", "video_b")}))
    complete = []
    for row in candidates:
        if row["video_a"] not in sizes or row["video_b"] not in sizes:
            continue
        row["video_bytes"] = sizes[row["video_a"]] + sizes[row["video_b"]]
        complete.append(row)

    by_toy: dict[str, list[dict]] = defaultdict(list)
    for row in complete:
        by_toy[row["toy_id"]].append(row)
    representatives = [
        min(rows, key=lambda row: (row["video_bytes"], -len(row["segments"]), row["sequence"]))
        for rows in by_toy.values()
    ]
    representatives.sort(key=lambda row: (row["video_bytes"] / max(1, len(row["segments"])), row["video_bytes"]))

    target_per_class = args.questions // 2
    selected, total_bytes, negative_capacity = [], 0, 0
    budget_bytes = int(args.budget_gb * (1024 ** 3))
    for row in representatives:
        if total_bytes + row["video_bytes"] > budget_bytes:
            continue
        selected.append(row)
        total_bytes += row["video_bytes"]
        negative_capacity += len(row["segments"]) - 1
        if len(selected) >= args.min_toys and negative_capacity >= target_per_class:
            break
    if len(selected) < args.min_toys or negative_capacity < target_per_class:
        raise RuntimeError(
            f"Budget yielded {len(selected)} toys and {negative_capacity} negative pairs; "
            f"need {args.min_toys} toys and {target_per_class} negatives"
        )

    toy_ids = sorted(row["toy_id"] for row in selected)
    fold_map = {toy_id: index % args.folds for index, toy_id in enumerate(toy_ids)}
    clips, positives, negatives = {}, [], []
    for row in selected:
        segment_clip_ids = []
        sequence_tag = hashlib.sha1(row["sequence"].encode()).hexdigest()[:8]
        for segment in row["segments"]:
            duration = segment["duration_seconds"]
            start_seconds = segment["start_frame_30fps"] / 30.0 + 0.20 * duration
            end_seconds = segment["start_frame_30fps"] / 30.0 + 0.80 * duration
            pair_ids = []
            for side, video_key in (("a", "video_a"), ("b", "video_b")):
                clip_id = f"{row['toy_id']}__{sequence_tag}__s{segment['index']:03d}__{side}"
                clips[clip_id] = {
                    "id": clip_id,
                    "toy_id": row["toy_id"],
                    "sequence": row["sequence"],
                    "view": VIEW_A if side == "a" else VIEW_B,
                    "video": row[video_key],
                    "segment_index": segment["index"],
                    "action": segment["action"],
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "frames": 8,
                }
                pair_ids.append(clip_id)
            segment_clip_ids.append((segment, pair_ids[0], pair_ids[1]))
            positives.append(
                {
                    "id": f"pos__{row['toy_id']}__{sequence_tag}__s{segment['index']:03d}",
                    "toy_id": row["toy_id"],
                    "sequence": row["sequence"],
                    "fold": fold_map[row["toy_id"]],
                    "left": pair_ids[0],
                    "right": pair_ids[1],
                    "target": 1,
                    "relation": "same synchronized coarse segment",
                }
            )
        for index in range(len(segment_clip_ids) - 1):
            left_segment, left_a, _ = segment_clip_ids[index]
            right_segment, _, right_b = segment_clip_ids[index + 1]
            negatives.append(
                {
                    "id": f"neg__{row['toy_id']}__{sequence_tag}__s{left_segment['index']:03d}_s{right_segment['index']:03d}",
                    "toy_id": row["toy_id"],
                    "sequence": row["sequence"],
                    "fold": fold_map[row["toy_id"]],
                    "left": left_a,
                    "right": right_b,
                    "target": 0,
                    "relation": "same toy, adjacent coarse segments",
                }
            )

    pairs = round_robin_take(positives, target_per_class) + round_robin_take(negatives, target_per_class)
    pairs.sort(key=lambda row: row["id"])
    used_clips = {row[key] for row in pairs for key in ("left", "right")}
    clips = {key: value for key, value in clips.items() if key in used_clips}
    used_videos = sorted({clips[key]["video"] for key in clips})
    videos = [{"path": path, "bytes": sizes[path]} for path in used_videos]

    manifest = {
        "schema_version": "assembly101-cross-view-replication-v1",
        "dataset": REPO_ID,
        "license": "CC BY-NC 4.0",
        "protocol": {
            "task": "binary cross-view procedural-state matching",
            "positive": "same sequence, same coarse segment, synchronized timestamps, different fixed views",
            "negative": "same sequence and toy, adjacent coarse segments, different fixed views",
            "views": [VIEW_A, VIEW_B],
            "annotation_fps": 30,
            "raw_video_fps": 60,
            "frames_per_clip": 8,
            "clip_interval": "interior 20%-80% of each annotated coarse segment",
            "evaluation": f"{args.folds}-fold toy-ID-disjoint out-of-fold",
            "questions": len(pairs),
            "class_balance": {"positive": target_per_class, "negative": target_per_class},
        },
        "selection": {
            "minimum_segment_seconds": args.min_segment_seconds,
            "maximum_segments_per_sequence": args.max_segments_per_sequence,
            "video_budget_gb": args.budget_gb,
            "selected_video_gb": total_bytes / (1024 ** 3),
            "selected_toys": toy_ids,
            "selected_sequences": [row["sequence"] for row in selected],
            "official_splits": {row["sequence"]: row["official_split"] for row in selected},
            "fold_map": fold_map,
        },
        "videos": videos,
        "clips": clips,
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"protocol": manifest["protocol"], "selection": manifest["selection"], "videos": len(videos), "clips": len(clips)}, indent=2))


if __name__ == "__main__":
    main()
