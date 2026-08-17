#!/usr/bin/env python3
"""Extract one deterministic shard of Assembly101 clip features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoImageProcessor, Dinov2Model

from run_replication import encode_clip, extract_frames, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-large")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    set_seed(args.seed)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clips = sorted(manifest["clips"].values(), key=lambda row: row["id"])
    clips = clips[args.shard_index :: args.shard_count]
    frame_root = args.work_root / "frames"
    feature_root = args.work_root / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    processor = AutoImageProcessor.from_pretrained(
        args.model, cache_dir=args.work_root / "model_cache"
    )
    model = Dinov2Model.from_pretrained(
        args.model,
        cache_dir=args.work_root / "model_cache",
        torch_dtype=torch.float16,
    ).to(device).eval()

    for position, clip in enumerate(clips, start=1):
        target = feature_root / f"{clip['id']}.pt"
        if not target.exists():
            frames = extract_frames(clip, args.data_root, frame_root)
            value = encode_clip(frames, processor, model, device, args.batch_size)
            temporary = target.with_suffix(f".shard{args.shard_index}.tmp")
            torch.save(value, temporary)
            temporary.replace(target)
        print(
            f"[feature-shard {args.shard_index}] {position}/{len(clips)} {clip['id']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
