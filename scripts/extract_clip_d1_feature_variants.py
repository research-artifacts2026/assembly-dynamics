#!/usr/bin/env python3
"""Extract CLIP D1 patch-token variants in one frozen-model forward pass."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import safetensors
import torch
import torch.nn.functional as functional
import transformers
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModelWithProjection

from extract_clip_d1_features import cache_path, d1_image_paths


VARIANTS = {
    "postln_projected": "normalize(visual_projection(post_layernorm(last_hidden_state_patch)))",
    "postln_hidden": "normalize(post_layernorm(last_hidden_state_patch))",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_feature(path: Path, source: Path, global_feature: torch.Tensor, patches: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "path": str(source),
            "global": global_feature.half(),
            "patches": patches.half(),
        },
        temporary,
    )
    temporary.replace(path)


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
    roots = {name: args.cache_root / name for name in VARIANTS}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)

    missing_by_variant = {
        name: {path for path in paths if not cache_path(root, path).exists()}
        for name, root in roots.items()
    }
    missing = sorted(set().union(*missing_by_variant.values()))

    processor = CLIPImageProcessor.from_pretrained(args.config_dir, local_files_only=True)
    config = CLIPConfig.from_pretrained(args.config_dir, local_files_only=True).vision_config
    model = CLIPVisionModelWithProjection(config)
    state = load_file(args.safetensors_model, device="cpu")
    missing_keys, _ = model.load_state_dict(state, strict=False)
    if missing_keys:
        raise RuntimeError(f"Missing CLIP vision weights: {missing_keys}")
    model = model.to(args.device).eval()

    for start in range(0, len(missing), args.batch_size):
        batch_paths = missing[start : start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(args.device)
        with torch.inference_mode():
            outputs = model(pixel_values=pixel_values)
            hidden = outputs.last_hidden_state.float()[:, 1:]
            postln = model.vision_model.post_layernorm(hidden)
            variants = {
                "postln_projected": functional.normalize(model.visual_projection(postln), dim=-1),
                "postln_hidden": functional.normalize(postln, dim=-1),
            }
            pooled = functional.normalize(outputs.image_embeds.float(), dim=-1)
        for index, (source, global_feature) in enumerate(zip(batch_paths, pooled.cpu())):
            for name, root in roots.items():
                if source in missing_by_variant[name]:
                    save_feature(
                        cache_path(root, source),
                        source,
                        global_feature,
                        variants[name][index].cpu(),
                    )

    model_sha256 = sha256_file(args.safetensors_model)
    path_digest = hashlib.sha256("\n".join(str(path) for path in paths).encode()).hexdigest()
    for name, root in roots.items():
        manifest = {
            "task": "IKEA-Bench D1 cross_view_matching",
            "model_name": args.model_name,
            "config_dir": str(args.config_dir),
            "safetensors_model": str(args.safetensors_model),
            "model_sha256": model_sha256,
            "patch_variant": name,
            "patch_definition": VARIANTS[name],
            "image_count": len(paths),
            "features_added": len(missing_by_variant[name]),
            "native_patch_grid": [7, 7],
            "global_dimension": 512,
            "patch_dimension": 512 if name == "postln_projected" else config.hidden_size,
            "paths_sha256": path_digest,
            "software": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "safetensors": safetensors.__version__,
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(json.dumps({name: str(root) for name, root in roots.items()}, indent=2))


if __name__ == "__main__":
    main()
