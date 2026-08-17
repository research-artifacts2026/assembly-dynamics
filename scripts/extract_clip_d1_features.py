#!/usr/bin/env python3
"""Cache projected CLIP-B/32 global and patch tokens for IKEA-Bench D1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as functional
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModelWithProjection


def cache_path(root: Path, path: Path) -> Path:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()
    return root / f"{digest}.pt"


def d1_image_paths(questions: list[dict], data_root: Path) -> list[Path]:
    paths: set[Path] = set()
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        for side in ("a", "b"):
            for relative in question[f"video_frames_{side}"]:
                path = (data_root / relative).resolve()
                if not path.exists():
                    raise FileNotFoundError(path)
                paths.add(path)
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--safetensors-model", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    paths = d1_image_paths(questions, data_root)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    missing = [path for path in paths if not cache_path(args.cache_root, path).exists()]

    processor = CLIPImageProcessor.from_pretrained(args.config_dir, local_files_only=True)
    config = CLIPConfig.from_pretrained(
        args.config_dir, local_files_only=True
    ).vision_config
    model = CLIPVisionModelWithProjection(config)
    state = load_file(args.safetensors_model, device="cpu")
    missing_keys, _ = model.load_state_dict(state, strict=False)
    if missing_keys:
        raise RuntimeError(f"Missing CLIP vision weights: {missing_keys}")
    model = model.to(args.device).eval()

    for start in range(0, len(missing), args.batch_size):
        batch_paths = missing[start : start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(args.device)
        with torch.inference_mode():
            outputs = model(pixel_values=pixel_values)
            hidden = outputs.last_hidden_state.float()
            projection = model.visual_projection
            patch_tokens = functional.normalize(projection(hidden[:, 1:]), dim=-1)
            pooled = functional.normalize(outputs.image_embeds.float(), dim=-1)
        for path, global_feature, patches in zip(
            batch_paths, pooled.cpu(), patch_tokens.cpu()
        ):
            target = cache_path(args.cache_root, path)
            temporary = target.with_suffix(".tmp")
            torch.save(
                {
                    "path": str(path),
                    "global": global_feature.half(),
                    "patches": patches.half(),
                },
                temporary,
            )
            temporary.replace(target)
        completed = min(start + len(batch_paths), len(missing))
        print(f"[clip-d1-cache] {completed}/{len(missing)}", flush=True)

    manifest = {
        "model_name": args.model_name,
        "config_dir": str(args.config_dir.resolve()),
        "safetensors_model": str(args.safetensors_model.resolve()),
        "task": "IKEA-Bench D1 cross_view_matching",
        "image_count": len(paths),
        "features_added": len(missing),
        "global_dimension": 512,
        "native_patch_grid": [7, 7],
        "projected_patch_dimension": 512,
        "cache_root": str(args.cache_root.resolve()),
        "paths_sha256": hashlib.sha256(
            "\n".join(str(path) for path in paths).encode()
        ).hexdigest(),
    }
    (args.cache_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
