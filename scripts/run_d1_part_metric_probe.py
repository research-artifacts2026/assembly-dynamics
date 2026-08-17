#!/usr/bin/env python3
"""Learn cross-view part correspondence from privileged masks, then probe D1."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from audit_oracle_coverage import video_id
from run_d1_mask_privileged_student import instance_labels, time_to_index
from run_d1_oracle import fit_logistic, metrics, predict, product_fold
from run_d1_patch_temporal_student import load_clip, set_seed, spatial_pool


def feature_path(root: Path, image: Path) -> Path:
    return root / f"{hashlib.sha1(str(image.resolve()).encode()).hexdigest()}.pt"


def build_part_data(annotations, images_root: Path, cache_root: Path, pool_side: int, folds: int):
    frames, instances, memory = [], [], {}
    for furniture in annotations:
        product = str(furniture.get("name"))
        fold = product_fold(product, folds)
        for step in furniture.get("steps", []):
            for video in step.get("video", []):
                vid = video_id(video.get("video_id", ""))
                for frame in video.get("frames", []):
                    if frame.get("frame_time") is None:
                        continue
                    image = (images_root / vid / f"{time_to_index(frame['frame_time']):010d}.jpg").resolve()
                    cache = feature_path(cache_root, image)
                    if not image.exists() or not cache.exists():
                        continue
                    key = str(cache)
                    if key not in memory:
                        payload = torch.load(cache, map_location="cpu", weights_only=True)
                        memory[key] = spatial_pool(payload["patches"], pool_side).half()
                    labels = instance_labels(frame.get("mask", []), pool_side)
                    frame_index = len(frames)
                    frames.append({"feature": key, "labels": labels, "fold": fold})
                    parts = frame.get("parts", []) or []
                    tokens = memory[key].float()
                    for label in sorted(set(labels.tolist()) - {0}):
                        if label - 1 >= len(parts):
                            continue
                        selected = labels == label
                        if not bool(selected.any()):
                            continue
                        instances.append({
                            "feature": tokens[selected].mean(0).half(), "product": product,
                            "signature": str(parts[label - 1]), "video_id": vid, "fold": fold,
                            "frame_index": frame_index,
                        })
    frame_x = torch.stack([memory[row["feature"]] for row in frames])
    frame_labels = torch.stack([row["labels"] for row in frames])
    frame_folds = torch.tensor([row["fold"] for row in frames])
    instance_x = torch.stack([row["feature"] for row in instances])
    instance_folds = torch.tensor([row["fold"] for row in instances])
    return frame_x, frame_labels, frame_folds, instance_x, instance_folds, instances


class PartMetric(nn.Module):
    def __init__(self, width: int, output: int = 128):
        super().__init__()
        self.projector = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(), nn.Linear(256, output))
        self.foreground = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def embed(self, value: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(value.float()), dim=-1)


def make_triplets(records: list[dict], folds: torch.Tensor, held_out: int, seed: int):
    eligible = [index for index, value in enumerate(folds.tolist()) if value != held_out]
    by_key, by_product = defaultdict(list), defaultdict(list)
    for index in eligible:
        row = records[index]
        by_key[(row["product"], row["signature"])].append(index)
        by_product[row["product"]].append(index)
    generator = torch.Generator().manual_seed(seed)
    triplets = []
    for anchor in eligible:
        row = records[anchor]
        positives = [value for value in by_key[(row["product"], row["signature"])] if value != anchor]
        cross_video = [value for value in positives if records[value]["video_id"] != row["video_id"]]
        negatives = [value for value in by_product[row["product"]] if records[value]["signature"] != row["signature"]]
        if not positives or not negatives:
            continue
        positive_pool = cross_video or positives
        p = positive_pool[int(torch.randint(len(positive_pool), (1,), generator=generator))]
        n = negatives[int(torch.randint(len(negatives), (1,), generator=generator))]
        triplets.append((anchor, p, n))
    return torch.tensor(triplets, dtype=torch.long)


def train_metric(model, frame_x, frame_labels, frame_folds, instance_x, instance_folds, records, fold, device, epochs, seed):
    triplets = make_triplets(records, instance_folds, fold, seed)
    train_frames = torch.where(frame_folds != fold)[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    final = {}
    model.train()
    for _ in range(epochs):
        order = triplets[torch.randperm(len(triplets))]
        for start in range(0, len(order), 512):
            batch = order[start:start + 512]
            anchor = model.embed(instance_x[batch[:, 0]].to(device))
            positive = model.embed(instance_x[batch[:, 1]].to(device))
            negative = model.embed(instance_x[batch[:, 2]].to(device))
            metric_loss = F.relu((anchor * negative).sum(-1) - (anchor * positive).sum(-1) + 0.2).mean()
            chosen = train_frames[torch.randint(len(train_frames), (min(64, len(train_frames)),))]
            patch = frame_x[chosen].reshape(-1, frame_x.shape[-1]).to(device)
            target = (frame_labels[chosen].reshape(-1) > 0).float().to(device)
            logits = model.foreground(patch.float()).squeeze(1)
            positives = target.sum().clamp_min(1)
            pos_weight = ((len(target) - positives) / positives).clamp(1, 10)
            foreground_loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            loss = metric_loss + 0.25 * foreground_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            final = {"total": float(loss.item()), "triplet": float(metric_loss.item()), "foreground": float(foreground_loss.item())}
    return {"triplets": len(triplets), "training_frames": len(train_frames), "final_batch_losses": final}


def correspondence_features(embedding: torch.Tensor, foreground: torch.Tensor, left: int, right: int, topk: int = 16):
    frame_scores, frame_means = [], []
    for time in range(embedding.shape[1]):
        indices_a = foreground[left, time].topk(topk).indices
        indices_b = foreground[right, time].topk(topk).indices
        a, b = embedding[left, time, indices_a], embedding[right, time, indices_b]
        similarity = a @ b.T
        rows, columns = linear_sum_assignment(-np.asarray(similarity.tolist()))
        row_index = torch.tensor(rows.tolist(), dtype=torch.long)
        column_index = torch.tensor(columns.tolist(), dtype=torch.long)
        matched = similarity[row_index, column_index]
        frame_scores.append(matched.mean())
        frame_means.append(F.cosine_similarity(a.mean(0).unsqueeze(0), b.mean(0).unsqueeze(0)).squeeze(0))
    scores, means = torch.stack(frame_scores), torch.stack(frame_means)
    all_a = embedding[left].reshape(-1, embedding.shape[-1])
    all_b = embedding[right].reshape(-1, embedding.shape[-1])
    similarity = all_a @ all_b.T
    left_best, right_best = similarity.max(1).values, similarity.max(0).values
    return [
        float(scores.mean()), float(scores.std()), float(scores[0]), float(scores[-1]),
        float((scores[-1] - scores[0])), float(means.mean()), float(means.std()),
        float(left_best.mean()), float(right_best.mean()), float(torch.cat((left_best, right_best)).std()),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--keyframes-root", type=Path, required=True)
    parser.add_argument("--keyframe-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--pool-side", type=int, default=8)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    annotations = json.loads(args.annotations.read_text())
    frame_x, frame_labels, frame_folds, instance_x, instance_folds, records = build_part_data(
        annotations, args.keyframes_root, args.keyframe_cache, args.pool_side, args.folds
    )
    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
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
                clips[key] = {"fold": fold, "patches": patch, "globals": global_blocks}
        pairs.append({"id": question["id"], "product": product, "fold": fold, "left": keys[0], "right": keys[1],
                      "target": float(bool(metadata["is_positive"]))})
    keys = list(clips)
    index = {key: value for value, key in enumerate(keys)}
    patch = torch.stack([clips[key]["patches"] for key in keys])
    globals_ = torch.stack([clips[key]["globals"] for key in keys])
    left = torch.tensor([index[row["left"]] for row in pairs])
    right = torch.tensor([index[row["right"]] for row in pairs])
    pair_folds = np.asarray([row["fold"] for row in pairs])
    targets = np.asarray([row["target"] for row in pairs])
    predictions = {name: np.zeros(len(pairs)) for name in ("raw", "part", "fused")}
    fold_reports = []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for fold in range(args.folds):
        set_seed(args.seed + fold)
        model = PartMetric(patch.shape[-1]).to(device)
        train_report = train_metric(model, frame_x, frame_labels, frame_folds, instance_x, instance_folds, records,
                                    fold, device, args.epochs, args.seed + fold)
        model.eval()
        with torch.no_grad():
            flat = patch.reshape(-1, patch.shape[-1]).to(device)
            embedding = model.embed(flat).reshape(*patch.shape[:-1], -1).cpu()
            foreground = model.foreground(flat.float()).sigmoid().reshape(*patch.shape[:-1]).cpu()
        part = np.asarray([correspondence_features(embedding, foreground, int(a), int(b))
                           for a, b in zip(left.tolist(), right.tolist())])
        raw_tensor = PartMetricRaw.features(globals_, left, right)
        raw = np.asarray(raw_tensor.tolist(), dtype=np.float64)
        sets = {"raw": raw, "part": part, "fused": np.concatenate((raw, part), axis=1)}
        train, test = pair_folds != fold, pair_folds == fold
        fold_row = {"fold": fold, "n": int(test.sum()), "pretrain": train_report}
        for name, values in sets.items():
            classifier = fit_logistic(values[train], targets[train], l2=0.1)
            probability = predict(classifier, values[test])
            predictions[name][test] = probability
            fold_row[name] = metrics(targets[test], probability >= 0.5)
        fold_reports.append(fold_row)

    scores = {name: metrics(targets, values >= 0.5) for name, values in predictions.items()}
    report = {
        "protocol": {"name": "Mask-supervised cross-view part metric + internal Hungarian correspondence",
                     "leakage_control": "metric training excludes held-out product fold", "inference": "RGB-only",
                     "epochs": args.epochs, "seed": args.seed},
        "coverage": {"privileged_frames": len(frame_x), "privileged_instances": len(instance_x),
                     "unique_d1_clips": len(clips), "d1_pairs": len(pairs)},
        "scores": scores, "delta_fused_vs_raw": scores["fused"]["accuracy"] - scores["raw"]["accuracy"],
        "folds": fold_reports,
        "ledger": [{**row, **{f"{name}_probability": float(values[i]) for name, values in predictions.items()}}
                   for i, row in enumerate(pairs)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "scores", "delta_fused_vs_raw")}, indent=2))


class PartMetricRaw:
    @staticmethod
    def features(globals_: torch.Tensor, left: torch.Tensor, right: torch.Tensor):
        a, b = globals_[left].float(), globals_[right].float()
        cosine = (a * b).sum(-1)
        difference = (a - b).flatten(1)
        return torch.cat((cosine, difference.abs().mean(1, keepdim=True), difference.norm(dim=1, keepdim=True)), dim=1)


if __name__ == "__main__":
    main()
