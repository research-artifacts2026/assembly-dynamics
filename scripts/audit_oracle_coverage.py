#!/usr/bin/env python3
"""Audit whether IKEA-Bench D1/T1 clips are covered by 4D annotations."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse


TIME_RE = re.compile(r"_t([0-9]+(?:\.[0-9]+)?)s(?:\.[^.]+)?$")


def video_id(value: str) -> str:
    if not value:
        return ""
    if "youtube.com" in value or "youtu.be" in value:
        parsed = urlparse(value)
        if parsed.netloc.endswith("youtu.be"):
            return parsed.path.strip("/")
        return parse_qs(parsed.query).get("v", [""])[0]
    return value


def frame_times(paths: list[str]) -> list[float]:
    values = []
    for path in paths:
        match = TIME_RE.search(path)
        if match:
            values.append(float(match.group(1)))
    return values


def populated(frame: dict, key: str) -> bool:
    value = frame.get(key)
    return value is not None and value != [] and value != {} and value != ""


def field_name(frame: dict, alternatives: tuple[str, ...]) -> str | None:
    for key in alternatives:
        if populated(frame, key):
            return key
    return None


def build_annotation_index(rows: list[dict]) -> tuple[dict, dict]:
    by_video_step: dict[tuple[str, int], list[dict]] = defaultdict(list)
    video_meta: dict[str, list[dict]] = defaultdict(list)
    for furniture in rows:
        for step in furniture.get("steps", []):
            step_id = int(step.get("step_id", -1))
            for video in step.get("video", []):
                vid = video_id(video.get("video_id", ""))
                if not vid:
                    continue
                record = {
                    "name": furniture.get("name"),
                    "category": furniture.get("category"),
                    "step_id": step_id,
                    "step_start": video.get("step_start"),
                    "step_end": video.get("step_end"),
                    "frames": video.get("frames", []),
                    "manual": step.get("manual", {}),
                }
                by_video_step[(vid, step_id)].append(record)
                video_meta[vid].append(record)
    return by_video_step, video_meta


def benchmark_clips(question: dict) -> list[dict]:
    task = question.get("task")
    metadata = question.get("metadata", {})
    if task == "step_recognition":
        return [{
            "side": "video",
            "video_id": video_id(metadata.get("video_id", "")),
            "step_id": int(question.get("answer_step_id", -1)),
            "paths": question.get("video_frames", []),
        }]
    if task == "cross_view_matching":
        return [
            {
                "side": "a",
                "video_id": video_id(metadata.get("video_a", "")),
                "step_id": int(metadata.get("step_a", -1)),
                "paths": question.get("video_frames_a", []),
            },
            {
                "side": "b",
                "video_id": video_id(metadata.get("video_b", "")),
                "step_id": int(metadata.get("step_b", -1)),
                "paths": question.get("video_frames_b", []),
            },
        ]
    return []


def nearest_distances(query_times: list[float], annotated: list[dict]) -> list[float]:
    annotated_times = [
        float(frame["frame_time"])
        for frame in annotated
        if frame.get("frame_time") is not None
    ]
    if not annotated_times:
        return []
    return [min(abs(value - candidate) for candidate in annotated_times) for value in query_times]


def summarize_clip(clip: dict, candidates: list[dict]) -> dict:
    times = frame_times(clip["paths"])
    annotated_frames = [frame for row in candidates for frame in row["frames"]]
    distances = nearest_distances(times, annotated_frames)
    nearest = None
    if distances:
        nearest = {
            "mean_sec": sum(distances) / len(distances),
            "max_sec": max(distances),
            "within_0_5s": sum(value <= 0.5 for value in distances),
            "within_1s": sum(value <= 1.0 for value in distances),
            "within_2s": sum(value <= 2.0 for value in distances),
        }
    fields = {
        "parts": sum(populated(frame, "parts") for frame in annotated_frames),
        "connections": sum(populated(frame, "connections") for frame in annotated_frames),
        "mask": sum(populated(frame, "mask") for frame in annotated_frames),
        "pose": sum(
            field_name(frame, ("extrinsics", "poses", "pose", "part_poses")) is not None
            for frame in annotated_frames
        ),
        "intrinsics": sum(populated(frame, "intrinsics") for frame in annotated_frames),
    }
    return {
        "side": clip["side"],
        "video_id": clip["video_id"],
        "step_id": clip["step_id"],
        "benchmark_frame_count": len(clip["paths"]),
        "benchmark_time_count": len(times),
        "annotation_record_count": len(candidates),
        "annotated_frame_count": len(annotated_frames),
        "fields": fields,
        "nearest": nearest,
    }


def aggregate(task_rows: list[dict]) -> dict:
    clips = [clip for row in task_rows for clip in row["clips"]]
    questions_covered = sum(all(c["annotation_record_count"] > 0 for c in row["clips"]) for row in task_rows)
    questions_masked = sum(all(c["fields"]["mask"] > 0 for c in row["clips"]) for row in task_rows)
    questions_pose = sum(all(c["fields"]["pose"] > 0 for c in row["clips"]) for row in task_rows)
    return {
        "questions": len(task_rows),
        "questions_with_all_clips_annotated": questions_covered,
        "questions_with_masks": questions_masked,
        "questions_with_pose": questions_pose,
        "clips": len(clips),
        "unique_video_steps": len({(c["video_id"], c["step_id"]) for c in clips}),
        "clips_annotated": sum(c["annotation_record_count"] > 0 for c in clips),
        "clips_with_masks": sum(c["fields"]["mask"] > 0 for c in clips),
        "clips_with_pose": sum(c["fields"]["pose"] > 0 for c in clips),
        "clips_with_nearest_within_1s": sum(
            c["nearest"] is not None and c["nearest"]["within_1s"] > 0 for c in clips
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    questions = json.loads(args.benchmark.read_text())
    annotations = json.loads(args.annotations.read_text())
    by_video_step, by_video = build_annotation_index(annotations)

    audited = []
    missing_reason = Counter()
    for question in questions:
        if question.get("task") not in {"step_recognition", "cross_view_matching"}:
            continue
        clips = []
        for clip in benchmark_clips(question):
            candidates = by_video_step.get((clip["video_id"], clip["step_id"]), [])
            if not candidates:
                if clip["video_id"] not in by_video:
                    missing_reason["video_missing"] += 1
                else:
                    missing_reason["step_missing_for_known_video"] += 1
            clips.append(summarize_clip(clip, candidates))
        audited.append({
            "id": question.get("id"),
            "task": question.get("task"),
            "product": question.get("product"),
            "answer": question.get("answer"),
            "clips": clips,
        })

    grouped = {
        task: [row for row in audited if row["task"] == task]
        for task in ("step_recognition", "cross_view_matching")
    }
    report = {
        "inputs": {
            "benchmark": str(args.benchmark),
            "annotations": str(args.annotations),
        },
        "annotation_index": {
            "furniture": len(annotations),
            "video_ids": len(by_video),
            "video_step_keys": len(by_video_step),
        },
        "summary": {task: aggregate(rows) for task, rows in grouped.items()},
        "missing_reasons": dict(missing_reason),
        "questions": audited,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({
        "annotation_index": report["annotation_index"],
        "summary": report["summary"],
        "missing_reasons": report["missing_reasons"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
