#!/usr/bin/env python3
"""Cache frozen high-resolution CLIP global and patch tokens for IKEA-Bench D1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from extract_clip_d1_features import cache_path, d1_image_paths


TOKEN_DEFINITION = "normalize(visual_projection(last_hidden_state_patch))"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--model-name", default="openai/clip-vit-large-patch14-336")
    parser.add_argument(
        "--revision", default="ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    all_paths = d1_image_paths(questions, data_root)
    assigned = all_paths[args.shard_index :: args.shard_count]
    args.cache_root.mkdir(parents=True, exist_ok=True)
    missing = [path for path in assigned if not cache_path(args.cache_root, path).exists()]

    processor = CLIPImageProcessor.from_pretrained(
        args.model_name, revision=args.revision, cache_dir=args.model_cache
    )
    dtype = torch.float16 if str(args.device).startswith("cuda") else torch.float32
    model = CLIPVisionModelWithProjection.from_pretrained(
        args.model_name,
        revision=args.revision,
        cache_dir=args.model_cache,
        torch_dtype=dtype,
    ).to(args.device).eval()

    for start in range(0, len(missing), args.batch_size):
        batch_paths = missing[start : start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(args.device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16,
            enabled=str(args.device).startswith("cuda"),
        ):
            outputs = model(pixel_values=pixels)
            projected = model.visual_projection(outputs.last_hidden_state[:, 1:])
        patches = F.normalize(projected.float(), dim=-1).cpu()
        pooled = F.normalize(outputs.image_embeds.float(), dim=-1).cpu()
        for source, global_feature, patch_tokens in zip(batch_paths, pooled, patches):
            target = cache_path(args.cache_root, source)
            temporary = target.with_suffix(f".shard{args.shard_index}.tmp")
            torch.save(
                {
                    "path": str(source),
                    "global": global_feature.half(),
                    "patches": patch_tokens.half(),
                },
                temporary,
            )
            temporary.replace(target)
        print(
            f"[clip-highres shard {args.shard_index}] "
            f"{min(start + len(batch_paths), len(missing))}/{len(missing)}",
            flush=True,
        )

    native_side = int(args.model_name.rsplit("-", 1)[-1]) // int(model.config.patch_size)
    manifest = {
        "schema_version": "clip-highres-d1-features-v1",
        "task": "IKEA-Bench D1 cross_view_matching",
        "model_name": args.model_name,
        "revision": args.revision,
        "token_definition": TOKEN_DEFINITION,
        "image_size": int(model.config.image_size),
        "patch_size": int(model.config.patch_size),
        "native_patch_grid": [native_side, native_side],
        "global_dimension": int(model.config.projection_dim),
        "projected_patch_dimension": int(model.config.projection_dim),
        "image_count": len(all_paths),
        "cached_count": sum(cache_path(args.cache_root, path).exists() for path in all_paths),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "assigned_count": len(assigned),
        "features_added": len(missing),
        "paths_sha256": hashlib.sha256(
            "\n".join(str(path) for path in all_paths).encode()
        ).hexdigest(),
        "software": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    (args.cache_root / f"manifest_shard_{args.shard_index:02d}.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    if args.shard_index == 0:
        (args.cache_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
