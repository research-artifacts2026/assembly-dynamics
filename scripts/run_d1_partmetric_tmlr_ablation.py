#!/usr/bin/env python3
"""TMLR ablations for part metric, assignment, foreground, and label efficiency."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from audit_oracle_coverage import video_id
from run_d1_oracle import fit_logistic, metrics, predict, product_fold
from run_d1_part_metric_probe import (
    PartMetric,
    PartMetricRaw,
    build_part_data,
    correspondence_features,
)
from run_d1_patch_temporal_student import load_clip, set_seed


def make_subset(
    records: list[dict],
    frame_folds: torch.Tensor,
    held_out: int,
    fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Select a deterministic fraction of labeled training frames and instances."""
    train_frames = torch.where(frame_folds != held_out)[0]
    if fraction >= 1.0:
        chosen_frames = train_frames.tolist()
    else:
        generator = torch.Generator().manual_seed(seed)
        order = train_frames[torch.randperm(len(train_frames), generator=generator)]
        count = max(1, math.ceil(fraction * len(train_frames)))
        chosen_frames = order[:count].tolist()
    chosen_set = set(chosen_frames)
    instances = [
        index
        for index, row in enumerate(records)
        if row["fold"] != held_out and row["frame_index"] in chosen_set
    ]
    return chosen_frames, instances


def make_triplets(records: list[dict], eligible: list[int], seed: int) -> torch.Tensor:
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
        positive = positive_pool[int(torch.randint(len(positive_pool), (1,), generator=generator))]
        negative = negatives[int(torch.randint(len(negatives), (1,), generator=generator))]
        triplets.append((anchor, positive, negative))
    if not triplets:
        raise RuntimeError(f"No valid triplets for {len(eligible)} eligible instances")
    return torch.tensor(triplets, dtype=torch.long)


def train_fraction(
    model: PartMetric,
    frame_x: torch.Tensor,
    frame_labels: torch.Tensor,
    frame_folds: torch.Tensor,
    instance_x: torch.Tensor,
    records: list[dict],
    fold: int,
    fraction: float,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict:
    train_frames, eligible_instances = make_subset(records, frame_folds, fold, fraction, seed)
    triplets = make_triplets(records, eligible_instances, seed)
    train_frames_tensor = torch.tensor(train_frames, dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    final = {}
    model.train()
    for _ in range(epochs):
        order = triplets[torch.randperm(len(triplets))]
        for start in range(0, len(order), 512):
            batch = order[start : start + 512]
            anchor = model.embed(instance_x[batch[:, 0]].to(device))
            positive = model.embed(instance_x[batch[:, 1]].to(device))
            negative = model.embed(instance_x[batch[:, 2]].to(device))
            metric_loss = F.relu(
                (anchor * negative).sum(-1) - (anchor * positive).sum(-1) + 0.2
            ).mean()
            chosen = train_frames_tensor[
                torch.randint(len(train_frames_tensor), (min(64, len(train_frames_tensor)),))
            ]
            patches = frame_x[chosen].reshape(-1, frame_x.shape[-1]).to(device)
            target = (frame_labels[chosen].reshape(-1) > 0).float().to(device)
            logits = model.foreground(patches.float()).squeeze(1)
            positives = target.sum().clamp_min(1)
            pos_weight = ((len(target) - positives) / positives).clamp(1, 10)
            foreground_loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            loss = metric_loss + 0.25 * foreground_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            final = {
                "total": float(loss.item()),
                "triplet": float(metric_loss.item()),
                "foreground": float(foreground_loss.item()),
            }
    return {
        "fraction": fraction,
        "labeled_frames": len(train_frames),
        "eligible_instances": len(eligible_instances),
        "triplets": len(triplets),
        "final_batch_losses": final,
    }


def summarize(values: list[torch.Tensor]) -> list[float]:
    sequence = torch.stack(values)
    return [
        float(sequence.mean()),
        float(sequence.std()),
        float(sequence[0]),
        float(sequence[-1]),
        float(sequence[-1] - sequence[0]),
    ]


def decomposition_features(
    embedding: torch.Tensor,
    foreground: torch.Tensor,
    raw_patch: torch.Tensor,
    left: int,
    right: int,
    topk: int,
) -> dict[str, list[float]]:
    learned_hungarian, learned_nearest, learned_centroid, raw_hungarian = [], [], [], []
    for time in range(embedding.shape[1]):
        indices_a = foreground[left, time].topk(topk).indices
        indices_b = foreground[right, time].topk(topk).indices
        a, b = embedding[left, time, indices_a], embedding[right, time, indices_b]
        similarity = a @ b.T
        rows, columns = linear_sum_assignment(-similarity.numpy())
        matched = similarity[torch.as_tensor(rows), torch.as_tensor(columns)]
        learned_hungarian.append(matched.mean())
        symmetric = torch.cat((similarity.max(1).values, similarity.max(0).values))
        learned_nearest.append(symmetric.mean())
        learned_centroid.append(F.cosine_similarity(a.mean(0)[None], b.mean(0)[None]).squeeze(0))

        raw_a = F.normalize(raw_patch[left, time, indices_a].float(), dim=-1)
        raw_b = F.normalize(raw_patch[right, time, indices_b].float(), dim=-1)
        raw_similarity = raw_a @ raw_b.T
        raw_rows, raw_columns = linear_sum_assignment(-raw_similarity.numpy())
        raw_matched = raw_similarity[torch.as_tensor(raw_rows), torch.as_tensor(raw_columns)]
        raw_hungarian.append(raw_matched.mean())

    nearest = summarize(learned_nearest)
    centroid = summarize(learned_centroid)
    return {
        "learned_hungarian_only": summarize(learned_hungarian),
        "learned_nearest_only": nearest,
        "learned_centroid_only": centroid,
        "learned_no_assignment": nearest + centroid,
        "raw_hungarian_same_foreground": summarize(raw_hungarian),
    }


def evaluate_features(
    values: np.ndarray,
    raw: np.ndarray,
    targets: np.ndarray,
    pair_folds: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    train, test = pair_folds != fold, pair_folds == fold
    part_classifier = fit_logistic(values[train], targets[train], l2=0.1)
    fused_values = np.concatenate((raw, values), axis=1)
    fused_classifier = fit_logistic(fused_values[train], targets[train], l2=0.1)
    part_probability = predict(part_classifier, values[test])
    fused_probability = predict(fused_classifier, fused_values[test])
    return part_probability, fused_probability, {
        "part": metrics(targets[test], part_probability >= 0.5),
        "fused": metrics(targets[test], fused_probability >= 0.5),
    }


def fraction_key(value: float) -> str:
    return f"{int(round(100 * value)):03d}pct"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--keyframes-root", type=Path, required=True)
    parser.add_argument("--keyframe-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fractions", default="0.1,0.25,0.5,1.0")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--pool-side", type=int, default=8)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fractions = [float(value) for value in args.fractions.split(",")]
    if 1.0 not in fractions:
        raise ValueError("Fractions must include 1.0 for the causal ablation")

    annotations = json.loads(args.annotations.read_text())
    frame_x, frame_labels, frame_folds, instance_x, _, records = build_part_data(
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
        pairs.append(
            {
                "id": question["id"],
                "product": product,
                "fold": fold,
                "left": keys[0],
                "right": keys[1],
                "target": float(bool(metadata["is_positive"])),
            }
        )
    keys = list(clips)
    index = {key: value for value, key in enumerate(keys)}
    patch = torch.stack([clips[key]["patches"] for key in keys])
    globals_ = torch.stack([clips[key]["globals"] for key in keys])
    left = torch.tensor([index[row["left"]] for row in pairs])
    right = torch.tensor([index[row["right"]] for row in pairs])
    pair_folds = np.asarray([row["fold"] for row in pairs])
    targets = np.asarray([row["target"] for row in pairs])
    raw = np.asarray(PartMetricRaw.features(globals_, left, right).tolist(), dtype=np.float64)
    predictions: dict[str, np.ndarray] = {"raw": np.zeros(len(pairs))}
    fold_reports = []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    variant_names = [
        "learned_current",
        "learned_hungarian_only",
        "learned_nearest_only",
        "learned_centroid_only",
        "learned_no_assignment",
        "raw_current_same_foreground",
        "raw_hungarian_same_foreground",
        "learned_current_all_tokens",
    ]
    for name in variant_names:
        predictions[f"part_{name}"] = np.zeros(len(pairs))
        predictions[f"fused_{name}"] = np.zeros(len(pairs))
    for fraction in fractions:
        key = fraction_key(fraction)
        predictions[f"part_labels_{key}"] = np.zeros(len(pairs))
        predictions[f"fused_labels_{key}"] = np.zeros(len(pairs))

    for fold in range(args.folds):
        train, test = pair_folds != fold, pair_folds == fold
        raw_classifier = fit_logistic(raw[train], targets[train], l2=0.1)
        raw_probability = predict(raw_classifier, raw[test])
        predictions["raw"][test] = raw_probability
        fold_row = {"fold": fold, "n": int(test.sum()), "raw": metrics(targets[test], raw_probability >= 0.5)}

        for fraction in fractions:
            set_seed(args.seed + fold)
            model = PartMetric(patch.shape[-1]).to(device)
            train_report = train_fraction(
                model,
                frame_x,
                frame_labels,
                frame_folds,
                instance_x,
                records,
                fold,
                fraction,
                device,
                args.epochs,
                args.seed + fold,
            )
            model.eval()
            with torch.no_grad():
                flat = patch.reshape(-1, patch.shape[-1]).to(device)
                embedding = model.embed(flat).reshape(*patch.shape[:-1], -1).cpu()
                foreground = model.foreground(flat.float()).sigmoid().reshape(*patch.shape[:-1]).cpu()
            current = np.asarray(
                [
                    correspondence_features(embedding, foreground, int(a), int(b), args.topk)
                    for a, b in zip(left.tolist(), right.tolist())
                ]
            )
            part_probability, fused_probability, scores = evaluate_features(
                current, raw, targets, pair_folds, fold
            )
            label_key = fraction_key(fraction)
            predictions[f"part_labels_{label_key}"][test] = part_probability
            predictions[f"fused_labels_{label_key}"][test] = fused_probability
            fraction_row = {"training": train_report, "scores": scores}

            if fraction == 1.0:
                raw_embedding = F.normalize(patch.float(), dim=-1)
                all_foreground = torch.ones_like(foreground)
                variants: dict[str, np.ndarray] = {
                    "learned_current": current,
                    "raw_current_same_foreground": np.asarray(
                        [
                            correspondence_features(raw_embedding, foreground, int(a), int(b), args.topk)
                            for a, b in zip(left.tolist(), right.tolist())
                        ]
                    ),
                    "learned_current_all_tokens": np.asarray(
                        [
                            correspondence_features(
                                embedding,
                                all_foreground,
                                int(a),
                                int(b),
                                embedding.shape[2],
                            )
                            for a, b in zip(left.tolist(), right.tolist())
                        ]
                    ),
                }
                decomposed = [
                    decomposition_features(embedding, foreground, patch, int(a), int(b), args.topk)
                    for a, b in zip(left.tolist(), right.tolist())
                ]
                for name in variant_names:
                    if name not in variants:
                        variants[name] = np.asarray([row[name] for row in decomposed])
                    part_prob, fused_prob, variant_score = evaluate_features(
                        variants[name], raw, targets, pair_folds, fold
                    )
                    predictions[f"part_{name}"][test] = part_prob
                    predictions[f"fused_{name}"][test] = fused_prob
                    fraction_row.setdefault("causal_ablation", {})[name] = variant_score
            fold_row.setdefault("label_efficiency", {})[label_key] = fraction_row
        fold_reports.append(fold_row)

    scores = {name: metrics(targets, values >= 0.5) for name, values in predictions.items()}
    report = {
        "protocol": {
            "name": "TMLR causal and label-efficiency ablation",
            "leakage_control": "all metric and classifier training excludes the held-out product fold",
            "inference": "RGB-only",
            "fractions": fractions,
            "fraction_unit": "randomly selected privileged training frames within each outer fold",
            "epochs": args.epochs,
            "seed": args.seed,
            "backbone_width": int(patch.shape[-1]),
            "topk": args.topk,
        },
        "coverage": {
            "privileged_frames": len(frame_x),
            "privileged_instances": len(instance_x),
            "unique_d1_clips": len(clips),
            "d1_pairs": len(pairs),
        },
        "scores": scores,
        "folds": fold_reports,
        "ledger": [
            {**row, **{f"{name}_probability": float(values[i]) for name, values in predictions.items()}}
            for i, row in enumerate(pairs)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"protocol": report["protocol"], "coverage": report["coverage"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
