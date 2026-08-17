#!/usr/bin/env python3
"""Replicate PartMetric on Assembly101 with training-only hand-box supervision.

Assembly101 has temporal active-object labels and 2D hand boxes, but no
pixel-level part masks.  This adaptation therefore uses the official hand box
at each privileged training frame as localization and its fine-grained noun as
the part identity.  Held-out toy folds never contribute privileged examples;
inference uses only the cached RGB DINOv2 patches.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from run_replication import (
    cluster_bootstrap,
    fit_logistic,
    metrics,
    predict,
    representation_features,
    set_seed,
)


VIEWS = {"C10095_rgb": "C10095:rgb", "C10119_rgb": "C10119:rgb"}


def canonical_sequence(value: str) -> str:
    for prefix in ("assembly_", "disassembly_"):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


class PartMetric(nn.Module):
    def __init__(self, width: int, output: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 256),
            nn.GELU(),
            nn.Linear(256, output),
        )
        self.foreground = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def embed(self, value: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(value.float()), dim=-1)


def set_run_seed(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)


def ensure_hand_boxes(manifest: dict, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    sequences = sorted(
        {canonical_sequence(clip["sequence"]) for clip in manifest["clips"].values()}
    )
    missing = [sequence for sequence in sequences if not (root / f"{sequence}.json").exists()]
    if not missing:
        return
    try:
        from huggingface_hub import HfFolder, hf_hub_url
        from remotezip import RemoteZip
    except ImportError as exc:
        raise RuntimeError(
            "Missing remotezip; install it or pre-extract AssemblyPoses hand_bboxes"
        ) from exc
    token = HfFolder.get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = hf_hub_url(
        "cvml-nus/assembly101", "AssemblyPoses.zip", repo_type="dataset"
    )
    prefix = "assembly101_camera_and_hand_poses/hand_bboxes"
    with RemoteZip(url, headers=headers) as archive:
        names = set(archive.namelist())
        for index, sequence in enumerate(missing, start=1):
            member = f"{prefix}/{sequence}.json"
            if member not in names:
                raise FileNotFoundError(f"AssemblyPoses has no hand boxes for {sequence}")
            target = root / f"{sequence}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(archive.read(member))
            temporary.replace(target)
            print(f"[hand-box] {index}/{len(missing)} {sequence}", flush=True)


def load_fine_intervals(annotation_root: Path, manifest: dict) -> dict:
    selected = {
        canonical_sequence(clip["sequence"]) for clip in manifest["clips"].values()
    }
    intervals: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    for split in ("train.csv", "validation.csv", "test.csv"):
        with (annotation_root / split).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                video = row["video"]
                sequence, filename = video.split("/", 1)
                view = filename.removesuffix(".mp4")
                if sequence not in selected or view not in VIEWS:
                    continue
                intervals[(sequence, view)].append(
                    (int(row["start_frame"]), int(row["end_frame"]), row["noun_cls"])
                )
    for values in intervals.values():
        values.sort()
    return intervals


def active_noun(
    intervals: dict, sequence: str, view: str, frame_30fps: int
) -> str | None:
    values = intervals.get((sequence, view), [])
    starts = [value[0] for value in values]
    position = bisect.bisect_right(starts, frame_30fps) - 1
    if position >= 0 and frame_30fps <= values[position][1]:
        return values[position][2]
    return None


def nearest_box(boxes: dict, frame_60fps: int, view: str) -> dict | None:
    for offset in (0, -1, 1, -2, 2):
        value = boxes.get(str(frame_60fps + offset), {}).get(VIEWS[view])
        if value:
            return value
    return None


def hand_token_mask(
    hands: dict, side: int = 8, width: int = 1920, height: int = 1080,
    resize_short: int = 256, crop: int = 224, box_scale: float = 1.25,
) -> torch.Tensor:
    scale = resize_short / min(width, height)
    resized_width, resized_height = width * scale, height * scale
    crop_left = (resized_width - crop) / 2.0
    crop_top = (resized_height - crop) / 2.0
    centers = (torch.arange(side, dtype=torch.float32) + 0.5) * (crop / side)
    yy, xx = torch.meshgrid(centers, centers, indexing="ij")
    selected = torch.zeros((side, side), dtype=torch.bool)
    for value in hands.values():
        if not isinstance(value, list) or len(value) != 3:
            continue
        center_x, center_y, radius = map(float, value)
        center_x = center_x * scale - crop_left
        center_y = center_y * scale - crop_top
        radius = max(1.0, radius * scale * box_scale)
        selected |= (xx - center_x).abs().le(radius) & (yy - center_y).abs().le(radius)
    if not bool(selected.any()) and hands:
        first = next(iter(hands.values()))
        center_x = float(first[0]) * scale - crop_left
        center_y = float(first[1]) * scale - crop_top
        distance = (xx - center_x).square() + (yy - center_y).square()
        selected.view(-1)[int(distance.argmin())] = True
    return selected.flatten()


def build_privileged_data(
    manifest: dict, features: dict, annotation_root: Path, box_root: Path,
    box_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict], dict]:
    intervals = load_fine_intervals(annotation_root, manifest)
    box_cache = {
        sequence: json.loads((box_root / f"{sequence}.json").read_text(encoding="utf-8"))
        for sequence in sorted(
            {canonical_sequence(clip["sequence"]) for clip in manifest["clips"].values()}
        )
    }
    frames, instances = [], []
    coverage = defaultdict(int)
    for clip in manifest["clips"].values():
        sequence = canonical_sequence(clip["sequence"])
        patches = features[clip["id"]]["patches"].float()
        timestamps = np.linspace(
            clip["start_seconds"], clip["end_seconds"], clip["frames"], endpoint=False
        )
        fold = int(manifest["selection"]["fold_map"][clip["toy_id"]])
        for time_index, timestamp in enumerate(timestamps):
            coverage["sampled_frames"] += 1
            noun = active_noun(
                intervals, sequence, clip["view"], int(round(timestamp * 30.0))
            )
            hands = nearest_box(
                box_cache[sequence], int(round(timestamp * 60.0)), clip["view"]
            )
            if noun is None:
                coverage["missing_noun"] += 1
                continue
            if hands is None:
                coverage["missing_hand_box"] += 1
                continue
            labels = hand_token_mask(hands, box_scale=box_scale)
            if not bool(labels.any()):
                coverage["empty_hand_box"] += 1
                continue
            frame_index = len(frames)
            frames.append({"feature": patches[time_index].half(), "labels": labels, "fold": fold})
            instances.append(
                {
                    "feature": patches[time_index][labels].mean(0).half(),
                    "toy_id": clip["toy_id"],
                    "signature": noun,
                    "view": clip["view"],
                    "sequence": sequence,
                    "fold": fold,
                    "frame_index": frame_index,
                }
            )
            coverage["privileged_frames"] += 1
    if not frames or not instances:
        raise RuntimeError("No privileged frames were constructed")
    frame_x = torch.stack([row["feature"] for row in frames])
    frame_labels = torch.stack([row["labels"] for row in frames])
    frame_folds = torch.tensor([row["fold"] for row in frames], dtype=torch.long)
    instance_x = torch.stack([row["feature"] for row in instances])
    instance_folds = torch.tensor([row["fold"] for row in instances], dtype=torch.long)
    coverage["privileged_instances"] = len(instances)
    coverage["active_nouns"] = len({row["signature"] for row in instances})
    return frame_x, frame_labels, frame_folds, instance_x, instance_folds, instances, dict(coverage)


def make_triplets(records: list[dict], folds: torch.Tensor, held_out: int, seed: int) -> torch.Tensor:
    eligible = [index for index, value in enumerate(folds.tolist()) if value != held_out]
    by_key, by_toy = defaultdict(list), defaultdict(list)
    for index in eligible:
        row = records[index]
        by_key[(row["toy_id"], row["signature"])].append(index)
        by_toy[row["toy_id"]].append(index)
    generator = torch.Generator().manual_seed(seed)
    triplets = []
    for anchor in eligible:
        row = records[anchor]
        positives = [
            value for value in by_key[(row["toy_id"], row["signature"])] if value != anchor
        ]
        cross_view = [value for value in positives if records[value]["view"] != row["view"]]
        negatives = [
            value for value in by_toy[row["toy_id"]]
            if records[value]["signature"] != row["signature"]
        ]
        if not positives or not negatives:
            continue
        positive_pool = cross_view or positives
        positive = positive_pool[int(torch.randint(len(positive_pool), (1,), generator=generator))]
        negative = negatives[int(torch.randint(len(negatives), (1,), generator=generator))]
        triplets.append((anchor, positive, negative))
    if not triplets:
        raise RuntimeError(f"No training triplets for held-out fold {held_out}")
    return torch.tensor(triplets, dtype=torch.long)


def train_metric(
    model: PartMetric, frame_x: torch.Tensor, frame_labels: torch.Tensor,
    frame_folds: torch.Tensor, instance_x: torch.Tensor, instance_folds: torch.Tensor,
    records: list[dict], fold: int, device: torch.device, epochs: int, seed: int,
) -> dict:
    triplets = make_triplets(records, instance_folds, fold, seed)
    train_frames = torch.where(frame_folds != fold)[0]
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
            chosen = train_frames[torch.randint(len(train_frames), (min(64, len(train_frames)),))]
            patch = frame_x[chosen].reshape(-1, frame_x.shape[-1]).to(device)
            target = (frame_labels[chosen].reshape(-1) > 0).float().to(device)
            logits = model.foreground(patch.float()).squeeze(1)
            positives = target.sum().clamp_min(1)
            pos_weight = ((len(target) - positives) / positives).clamp(1, 10)
            foreground_loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight
            )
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
        "triplets": len(triplets),
        "training_frames": len(train_frames),
        "final_batch_losses": final,
    }


def embed_clips(
    model: PartMetric, patch: torch.Tensor, device: torch.device, batch: int = 32768
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = patch.reshape(-1, patch.shape[-1])
    embeddings, foreground = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            value = flat[start : start + batch].to(device)
            embeddings.append(model.embed(value).cpu())
            foreground.append(model.foreground(value.float()).sigmoid().squeeze(1).cpu())
    shape = patch.shape[:-1]
    return torch.cat(embeddings).reshape(*shape, -1), torch.cat(foreground).reshape(*shape)


def correspondence_features(
    embedding: torch.Tensor, foreground: torch.Tensor, left: int, right: int,
    topk: int = 16,
) -> np.ndarray:
    frame_scores, frame_means = [], []
    for time in range(embedding.shape[1]):
        indices_a = foreground[left, time].topk(topk).indices
        indices_b = foreground[right, time].topk(topk).indices
        a, b = embedding[left, time, indices_a], embedding[right, time, indices_b]
        similarity = a @ b.T
        rows, columns = linear_sum_assignment(-similarity.numpy())
        matched = similarity[torch.from_numpy(rows), torch.from_numpy(columns)]
        frame_scores.append(matched.mean())
        frame_means.append(
            F.cosine_similarity(a.mean(0)[None], b.mean(0)[None]).squeeze(0)
        )
    scores, means = torch.stack(frame_scores), torch.stack(frame_means)
    all_a = embedding[left].reshape(-1, embedding.shape[-1])
    all_b = embedding[right].reshape(-1, embedding.shape[-1])
    similarity = all_a @ all_b.T
    left_best, right_best = similarity.max(1).values, similarity.max(0).values
    return np.asarray(
        [
            float(scores.mean()), float(scores.std()), float(scores[0]), float(scores[-1]),
            float(scores[-1] - scores[0]), float(means.mean()), float(means.std()),
            float(left_best.mean()), float(right_best.mean()),
            float(torch.cat((left_best, right_best)).std()),
        ],
        dtype=np.float64,
    )


def fold_predictions(values: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    probability = np.zeros(len(y), dtype=np.float64)
    reports = []
    for fold in sorted(set(folds.tolist())):
        train, test = folds != fold, folds == fold
        classifier = fit_logistic(values[train], y[train], l2=0.1)
        probability[test] = predict(classifier, values[test])
        reports.append({"fold": int(fold), **metrics(y[test], probability[test])})
    return probability, reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--privileged-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--box-scale", type=float, default=1.25)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[53, 54, 55])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    ensure_hand_boxes(manifest, args.privileged_root)
    features = {
        clip_id: torch.load(args.work_root / "features" / f"{clip_id}.pt", map_location="cpu")
        for clip_id in manifest["clips"]
    }
    clip_ids = list(manifest["clips"])
    clip_index = {clip_id: index for index, clip_id in enumerate(clip_ids)}
    patch = torch.stack([features[clip_id]["patches"] for clip_id in clip_ids])
    frame_x, frame_labels, frame_folds, instance_x, instance_folds, records, coverage = (
        build_privileged_data(
            manifest, features, args.annotation_root, args.privileged_root, args.box_scale
        )
    )
    pairs = manifest["pairs"]
    left = torch.tensor([clip_index[row["left"]] for row in pairs], dtype=torch.long)
    right = torch.tensor([clip_index[row["right"]] for row in pairs], dtype=torch.long)
    y = np.asarray([row["target"] for row in pairs], dtype=np.float64)
    folds = np.asarray([row["fold"] for row in pairs], dtype=np.int64)

    raw_values = []
    for row in pairs:
        values = representation_features(features[row["left"]], features[row["right"]])
        raw_values.append(values["raw_patch_composite"])
    raw_values = np.stack(raw_values)
    raw_probability, raw_folds = fold_predictions(raw_values, y, folds)

    seed_reports, seed_probabilities = [], []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        fused_probability = np.zeros(len(y), dtype=np.float64)
        part_probability = np.zeros(len(y), dtype=np.float64)
        fold_reports = []
        for fold in sorted(set(folds.tolist())):
            set_run_seed(seed + fold)
            model = PartMetric(patch.shape[-1]).to(device)
            training = train_metric(
                model, frame_x, frame_labels, frame_folds, instance_x, instance_folds,
                records, fold, device, args.epochs, seed + fold,
            )
            embedding, foreground = embed_clips(model, patch, device)
            part_values = np.stack(
                [
                    correspondence_features(
                        embedding, foreground, int(a), int(b), topk=args.topk
                    )
                    for a, b in zip(left.tolist(), right.tolist())
                ]
            )
            fused_values = np.concatenate((raw_values, part_values), axis=1)
            train, test = folds != fold, folds == fold
            part_classifier = fit_logistic(part_values[train], y[train], l2=0.1)
            fused_classifier = fit_logistic(fused_values[train], y[train], l2=0.1)
            part_probability[test] = predict(part_classifier, part_values[test])
            fused_probability[test] = predict(fused_classifier, fused_values[test])
            fold_reports.append(
                {
                    "fold": int(fold),
                    "n": int(test.sum()),
                    "training": training,
                    "partmetric_only": metrics(y[test], part_probability[test]),
                    "partmetric_a101": metrics(y[test], fused_probability[test]),
                }
            )
            del model, embedding, foreground
            if device.type == "cuda":
                torch.cuda.empty_cache()
        seed_probabilities.append(fused_probability)
        seed_reports.append(
            {
                "seed": seed,
                "scores": {
                    "partmetric_only": metrics(y, part_probability),
                    "partmetric_a101": metrics(y, fused_probability),
                },
                "folds": fold_reports,
            }
        )
        print(f"[seed {seed}] {metrics(y, fused_probability)['accuracy']:.6f}", flush=True)

    ensemble_probability = np.mean(np.stack(seed_probabilities), axis=0)
    accuracies = np.asarray(
        [row["scores"]["partmetric_a101"]["accuracy"] for row in seed_reports]
    )
    ledger = []
    for index, row in enumerate(pairs):
        ledger.append(
            {
                **row,
                "raw_patch_composite_probability": float(raw_probability[index]),
                "partmetric_a101_probability": float(ensemble_probability[index]),
                **{
                    f"partmetric_a101_seed_{seed}_probability": float(seed_probabilities[position][index])
                    for position, seed in enumerate(args.seeds)
                },
            }
        )
    contrast = cluster_bootstrap(
        ledger, "partmetric_a101", "raw_patch_composite", args.bootstrap, 20260831
    )
    report = {
        "schema_version": "assembly101-partmetric-a101-v1",
        "protocol": {
            **manifest["protocol"],
            "method": "PartMetric-A101 (box-supervised adaptation)",
            "privileged_localization": "training-only official 2D hand boxes, expanded 1.25x",
            "privileged_identity": "training-only fine-grained active-object noun",
            "leakage_control": "held-out toy fold excluded from metric and foreground training",
            "inference": "RGB-only cached DINOv2-L patches",
            "mask_equivalence": False,
            "epochs": args.epochs,
            "topk": args.topk,
            "seeds": args.seeds,
        },
        "coverage": {**coverage, "clips": len(clip_ids), "pairs": len(pairs)},
        "scores": {
            "raw_patch_composite": metrics(y, raw_probability),
            "partmetric_a101_ensemble": metrics(y, ensemble_probability),
            "partmetric_a101_mean_accuracy": float(accuracies.mean()),
            "partmetric_a101_population_sd": float(accuracies.std()),
        },
        "contrast_partmetric_minus_raw": contrast,
        "raw_folds": raw_folds,
        "seeds": seed_reports,
        "ledger": ledger,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "id", "toy_id", "fold", "target", "raw_patch_composite_probability",
            "partmetric_a101_probability",
            *[f"partmetric_a101_seed_{seed}_probability" for seed in args.seeds],
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fieldnames} for row in ledger])
    print(
        json.dumps(
            {
                "coverage": report["coverage"],
                "scores": report["scores"],
                "contrast": contrast,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
