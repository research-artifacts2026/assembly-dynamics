#!/usr/bin/env python3
"""D1 student pretrained with product-disjoint IMAW mask/state supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

from audit_oracle_coverage import build_annotation_index, video_id
from run_d1_oracle import clip_state, metrics, product_fold
from run_d1_patch_temporal_student import PatchTemporalStudent, load_clip, set_seed, spatial_pool
from run_d1_student import state_descriptor


PRETRAIN_DESCRIPTOR_NAMES = [
    "atomic_count", "group_count", "singleton_count", "pair_group_count", "large_group_count",
    "connection_count", "visible_mask_count", "pose_count", "pose_pair_count",
    "pose_distance_mean", "pose_distance_std", "pose_distance_max",
]


def time_to_index(value: float, fps: int = 30) -> int:
    return int(round(float(value) * fps))


def feature_path(root: Path, image_path: Path) -> Path:
    digest = hashlib.sha1(str(image_path.resolve()).encode("utf-8")).hexdigest()
    return root / f"{digest}.pt"


def group_sizes(parts: list[str]) -> list[int]:
    return [len([value for value in str(group).split(",") if value != ""]) for group in parts]


def frame_descriptor(frame: dict) -> list[float]:
    sizes = group_sizes(frame.get("parts", []))
    translations = []
    for matrix in frame.get("extrinsics", []) or []:
        if len(matrix) >= 3 and all(len(row) >= 4 for row in matrix[:3]):
            translations.append([float(matrix[index][3]) for index in range(3)])
    distances = []
    for left in range(len(translations)):
        for right in range(left + 1, len(translations)):
            distances.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(translations[left], translations[right]))))
    return [
        float(sum(sizes)), float(len(sizes)), float(sum(value == 1 for value in sizes)),
        float(sum(value == 2 for value in sizes)), float(sum(value >= 3 for value in sizes)),
        float(len(frame.get("connections", []) or [])), float(len(frame.get("mask", []) or [])),
        float(len(translations)), float(len(distances)), float(mean(distances) if distances else 0.0),
        float(pstdev(distances) if len(distances) > 1 else 0.0), float(max(distances) if distances else 0.0),
    ]


def transformed_mask(mask: np.ndarray, resize_short: int = 256, crop: int = 224, grid: int = 8) -> np.ndarray:
    height, width = mask.shape
    scale = resize_short / min(height, width)
    resized = Image.fromarray(mask.astype("uint8") * 255).resize(
        (round(width * scale), round(height * scale)), Image.Resampling.NEAREST
    )
    left = max(0, (resized.width - crop) // 2)
    top = max(0, (resized.height - crop) // 2)
    cropped = resized.crop((left, top, left + crop, top + crop))
    return np.asarray(cropped.resize((grid, grid), Image.Resampling.NEAREST)) > 0


def instance_labels(rles: list[dict], grid: int = 8) -> torch.Tensor:
    labels = np.zeros((grid, grid), dtype=np.int16)
    for index, rle in enumerate(rles or []):
        if not isinstance(rle, dict) or "counts" not in rle or "size" not in rle:
            continue
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = decoded[:, :, 0]
        labels[transformed_mask(decoded, grid=grid)] = index + 1
    return torch.tensor(labels.reshape(-1).tolist(), dtype=torch.long)


def build_pretraining_data(annotations: list[dict], images_root: Path, cache_root: Path, pool_side: int, folds: int):
    rows, feature_memory = [], {}
    for furniture in annotations:
        product = str(furniture.get("name"))
        fold = product_fold(product, folds)
        for step in furniture.get("steps", []):
            for video in step.get("video", []):
                vid = video_id(video.get("video_id", ""))
                for frame in video.get("frames", []):
                    if frame.get("frame_time") is None:
                        continue
                    index = time_to_index(frame["frame_time"])
                    image = (images_root / vid / f"{index:010d}.jpg").resolve()
                    cache = feature_path(cache_root, image)
                    if not image.exists() or not cache.exists():
                        continue
                    key = str(cache)
                    if key not in feature_memory:
                        payload = torch.load(cache, map_location="cpu", weights_only=True)
                        feature_memory[key] = spatial_pool(payload["patches"], pool_side).half()
                    rows.append({
                        "product": product, "fold": fold, "feature": key,
                        "labels": instance_labels(frame.get("mask", []), pool_side),
                        "descriptor": torch.tensor(frame_descriptor(frame), dtype=torch.float32),
                    })
    features = torch.stack([feature_memory[row["feature"]] for row in rows])
    labels = torch.stack([row["labels"] for row in rows])
    descriptors = torch.stack([row["descriptor"] for row in rows])
    row_folds = torch.tensor([row["fold"] for row in rows])
    return features, labels, descriptors, row_folds


def affinity_loss(attention: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    membership = attention.transpose(1, 2).clamp_min(1e-8)
    membership = membership / membership.sum(-1, keepdim=True)
    prediction = (membership @ membership.transpose(1, 2)).clamp(1e-5, 1 - 1e-5)
    foreground = labels > 0
    target = (labels.unsqueeze(2) == labels.unsqueeze(1)) & foreground.unsqueeze(2) & foreground.unsqueeze(1)
    valid = foreground.unsqueeze(2) | foreground.unsqueeze(1)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    weights = 1.0 + 4.0 * target.float()
    losses = F.binary_cross_entropy(prediction, target.float(), reduction="none") * weights
    return losses[valid].mean()


def pretrain_fold(model, features, labels, descriptors, row_folds, fold, device, epochs, batch_size, lr):
    head = nn.Sequential(nn.Linear(model.frame_projection[-1].normalized_shape[0], 128), nn.GELU(), nn.Linear(128, descriptors.shape[1])).to(device)
    train = torch.where(row_folds != fold)[0]
    mean_value = descriptors[train].mean(0)
    std_value = descriptors[train].std(0).clamp_min(1e-3)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-3)
    final = {}
    model.train()
    for _ in range(epochs):
        order = train[torch.randperm(len(train))]
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            x = features[indices].to(device)
            y_labels = labels[indices].to(device)
            y_descriptor = ((descriptors[indices] - mean_value) / std_value).to(device)
            optimizer.zero_grad(set_to_none=True)
            frame_embedding, attention = model.encode_frames(x, need_weights=True)
            descriptor_loss = F.smooth_l1_loss(head(frame_embedding), y_descriptor)
            mask_loss = affinity_loss(attention, y_labels)
            loss = descriptor_loss + mask_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            final = {"total": float(loss.item()), "descriptor": float(descriptor_loss.item()), "mask_affinity": float(mask_loss.item())}
    return {"training_frames": len(train), "final_batch_losses": final}, head


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--keyframes-root", type=Path, required=True)
    parser.add_argument("--keyframe-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pool-side", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--baseline-accuracy", type=float, default=0.5914285714285714)
    args = parser.parse_args()

    annotations = json.loads(args.annotations.read_text())
    pre_x, pre_labels, pre_y, pre_folds = build_pretraining_data(
        annotations, args.keyframes_root, args.keyframe_cache, args.pool_side, args.folds
    )
    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    _, by_video = build_annotation_index(annotations)
    clips, pairs = {}, []
    for question in questions:
        if question.get("task") != "cross_view_matching":
            continue
        metadata, product = question["metadata"], question["product"]
        fold, keys = product_fold(product, args.folds), []
        for side in ("a", "b"):
            vid, paths = video_id(metadata[f"video_{side}"]), question[f"video_frames_{side}"]
            key = (vid, tuple(paths))
            keys.append(key)
            if key not in clips:
                patch, global_blocks = load_clip(paths, data_root, args.benchmark_cache, 8, args.pool_side)
                clips[key] = {"fold": fold, "patches": patch, "globals": global_blocks,
                              "teacher": torch.tensor(state_descriptor(clip_state(by_video.get(vid, []), paths)), dtype=torch.float32)}
        pairs.append({"id": question["id"], "product": product, "fold": fold, "left": keys[0], "right": keys[1],
                      "target": float(bool(metadata["is_positive"]))})

    keys = list(clips)
    key_index = {key: index for index, key in enumerate(keys)}
    patches = torch.stack([clips[key]["patches"] for key in keys])
    globals_ = torch.stack([clips[key]["globals"] for key in keys])
    teachers = torch.stack([clips[key]["teacher"] for key in keys])
    clip_folds = torch.tensor([clips[key]["fold"] for key in keys])
    pair_folds = torch.tensor([row["fold"] for row in pairs])
    left = torch.tensor([key_index[row["left"]] for row in pairs])
    right = torch.tensor([key_index[row["right"]] for row in pairs])
    targets = torch.tensor([row["target"] for row in pairs])
    predictions = torch.zeros(len(pairs))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fold_reports = []

    for fold in range(args.folds):
        set_seed(args.seed + fold)
        model = PatchTemporalStudent(patches.shape[-1], teachers.shape[-1], args.hidden).to(device)
        pretrain_report, _ = pretrain_fold(
            model, pre_x, pre_labels, pre_y, pre_folds, fold, device,
            args.pretrain_epochs, args.batch_size, 5e-4
        )
        x, g, y = patches.to(device), globals_.to(device), teachers.to(device)
        l, r, pair_y = left.to(device), right.to(device), targets.to(device)
        train_clips, train_pairs = (clip_folds != fold).to(device), (pair_folds != fold).to(device)
        teacher_mean, teacher_std = y[train_clips].mean(0), y[train_clips].std(0).clamp_min(1e-3)
        standardized_teacher = (y - teacher_mean) / teacher_std
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
        final_losses = {}
        model.train()
        for _ in range(args.finetune_epochs):
            optimizer.zero_grad(set_to_none=True)
            embedding, predicted_state = model.encode(x)
            logits = model.pair_logits(embedding, g, l, r)
            pair_loss = F.binary_cross_entropy_with_logits(logits[train_pairs], pair_y[train_pairs])
            teacher_loss = F.smooth_l1_loss(predicted_state[train_clips], standardized_teacher[train_clips])
            loss = pair_loss + 0.35 * teacher_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            final_losses = {"total": float(loss.item()), "pair": float(pair_loss.item()), "teacher": float(teacher_loss.item())}
        model.eval()
        with torch.no_grad():
            embedding, _ = model.encode(x)
            probabilities = model.pair_logits(embedding, g, l, r).sigmoid().cpu()
        test = pair_folds == fold
        predictions[test] = probabilities[test]
        fold_reports.append({"fold": fold, "n": int(test.sum()), "pretrain": pretrain_report,
                             "finetune_final_losses": final_losses,
                             "metrics": metrics(np.asarray(targets[test].tolist()), np.asarray((probabilities[test] >= 0.5).tolist()))})

    overall = metrics(np.asarray(targets.tolist()), np.asarray((predictions >= 0.5).tolist()))
    report = {
        "protocol": {
            "name": "Mask-affinity privileged local-slot pretraining + temporal D1 student",
            "pretraining": "IMAW COCO-RLE instance affinity and 4D frame descriptors",
            "leakage_control": "for each OOF fold, exclude privileged frames from the held-out product fold",
            "inference": "RGB-only DINOv2-large patch tokens",
            "pretrain_epochs": args.pretrain_epochs, "finetune_epochs": args.finetune_epochs,
            "pool_side": args.pool_side, "seed": args.seed,
        },
        "coverage": {"privileged_frames": len(pre_x), "privileged_products_folds": torch.bincount(pre_folds, minlength=args.folds).tolist(),
                     "unique_d1_clips": len(clips), "d1_pairs": len(pairs)},
        "oof": overall,
        "baseline_accuracy": args.baseline_accuracy,
        "absolute_delta_vs_baseline": overall["accuracy"] - args.baseline_accuracy,
        "passes_plus_3pt_gate": overall["accuracy"] >= args.baseline_accuracy + 0.03,
        "folds": fold_reports,
        "ledger": [{**row, "probability": float(predictions[index])} for index, row in enumerate(pairs)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "oof", "baseline_accuracy", "absolute_delta_vs_baseline", "passes_plus_3pt_gate")}, indent=2))


if __name__ == "__main__":
    main()
