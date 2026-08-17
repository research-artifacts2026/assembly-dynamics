#!/usr/bin/env python3
"""Train a local-token temporal student with privileged 4D supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_oracle_coverage import build_annotation_index, video_id
from run_d1_oracle import clip_state, metrics, product_fold
from run_d1_student import DESCRIPTOR_NAMES, state_descriptor


def spatial_pool(patches: torch.Tensor, side: int = 4) -> torch.Tensor:
    token_count, width = patches.shape
    source_side = int(round(token_count ** 0.5))
    if source_side * source_side != token_count:
        raise ValueError(f"Expected a square patch grid, got {tuple(patches.shape)}")
    grid = patches.T.reshape(1, width, source_side, source_side).float()
    pooled = F.adaptive_avg_pool2d(grid, (side, side))
    return pooled.reshape(width, side * side).T


def select_frames(values: list[torch.Tensor], max_frames: int) -> list[torch.Tensor]:
    if len(values) > max_frames:
        indices = torch.linspace(0, len(values) - 1, max_frames).round().long().tolist()
        values = [values[index] for index in indices]
    if not values:
        raise ValueError("A clip must contain at least one cached frame")
    return values + [values[-1]] * (max_frames - len(values))


def load_clip(paths: list[str], data_root: Path, cache_root: Path, max_frames: int, pool_side: int):
    local, global_values = [], []
    for relative in paths:
        absolute = (data_root / relative).resolve()
        digest = hashlib.sha1(str(absolute).encode("utf-8")).hexdigest()
        payload = torch.load(cache_root / f"{digest}.pt", map_location="cpu", weights_only=True)
        local.append(spatial_pool(payload["patches"], pool_side).half())
        global_values.append(payload["global"].float())
    local = select_frames(local, max_frames)
    global_values = select_frames(global_values, max_frames)
    values = torch.stack(global_values)
    window = min(2, len(values))
    blocks = torch.stack((values.mean(0), values[:window].mean(0), values[-window:].mean(0), values[-window:].mean(0) - values[:window].mean(0)))
    return torch.stack(local), F.normalize(blocks, dim=-1).half()


class PatchTemporalStudent(nn.Module):
    def __init__(self, input_dim: int, teacher_dim: int, hidden: int = 128, slots: int = 4):
        super().__init__()
        self.patch_norm = nn.LayerNorm(input_dim)
        self.patch_projection = nn.Linear(input_dim, hidden)
        self.slot_queries = nn.Parameter(torch.randn(slots, hidden) * 0.02)
        self.slot_attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.frame_projection = nn.Sequential(
            nn.Linear(slots * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.temporal = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.clip_projection = nn.Sequential(
            nn.Linear(hidden * 4, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.state_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, teacher_dim))
        self.pair_head = nn.Sequential(
            nn.Linear(hidden * 2 + 6, hidden), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden, 1)
        )

    def encode_frames(self, patches: torch.Tensor, need_weights: bool = False):
        batch, tokens, _ = patches.shape
        values = self.patch_projection(self.patch_norm(patches.float()))
        queries = self.slot_queries.unsqueeze(0).expand(batch, -1, -1)
        slots, weights = self.slot_attention(
            queries, values, values, need_weights=need_weights, average_attn_weights=True
        )
        frames = self.frame_projection(slots.flatten(1))
        return frames, weights

    def encode(self, patches: torch.Tensor):
        batch, time, tokens, width = patches.shape
        frames, _ = self.encode_frames(patches.reshape(batch * time, tokens, width))
        frames = frames.reshape(batch, time, -1)
        trajectory, _ = self.temporal(frames)
        summary = torch.cat((
            trajectory.mean(1), trajectory[:, 0], trajectory[:, -1], trajectory[:, -1] - trajectory[:, 0]
        ), dim=-1)
        embedding = self.clip_projection(summary)
        return embedding, self.state_head(embedding)

    @staticmethod
    def raw_pair_features(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        cosine = (left.float() * right.float()).sum(-1)
        difference = (left.float() - right.float()).flatten(1)
        return torch.cat((cosine, difference.abs().mean(1, keepdim=True), difference.norm(dim=1, keepdim=True)), dim=1)

    def pair_logits(self, embedding: torch.Tensor, globals_: torch.Tensor, left: torch.Tensor, right: torch.Tensor):
        left_embedding, right_embedding = embedding[left], embedding[right]
        pair = torch.cat((
            (left_embedding - right_embedding).abs(),
            left_embedding * right_embedding,
            self.raw_pair_features(globals_[left], globals_[right]),
        ), dim=1)
        return self.pair_head(pair).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--teacher-weight", type=float, default=0.35)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--pool-side", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    questions = json.loads((data_root / "qa_benchmark.json").read_text())
    annotations = json.loads(args.annotations.read_text())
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
                patches, global_blocks = load_clip(paths, data_root, args.cache_root, args.max_frames, args.pool_side)
                clips[key] = {
                    "fold": fold,
                    "patches": patches,
                    "globals": global_blocks,
                    "teacher": torch.tensor(state_descriptor(clip_state(by_video.get(vid, []), paths)), dtype=torch.float32),
                }
        pairs.append({
            "id": question["id"], "product": product, "fold": fold,
            "left": keys[0], "right": keys[1], "target": float(bool(metadata["is_positive"])),
        })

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
    fold_reports = []
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for fold in range(args.folds):
        set_seed(args.seed + fold)
        model = PatchTemporalStudent(patches.shape[-1], teachers.shape[-1], args.hidden).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
        x = patches.to(device)
        g = globals_.to(device)
        y = teachers.to(device)
        pair_y = targets.to(device)
        l, r = left.to(device), right.to(device)
        train_clips = (clip_folds != fold).to(device)
        train_pairs = (pair_folds != fold).to(device)
        teacher_mean = y[train_clips].mean(0)
        teacher_std = y[train_clips].std(0).clamp_min(1e-3)
        standardized_teacher = (y - teacher_mean) / teacher_std
        final_losses = {}
        model.train()
        for _ in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            embedding, predicted_state = model.encode(x)
            logits = model.pair_logits(embedding, g, l, r)
            pair_loss = F.binary_cross_entropy_with_logits(logits[train_pairs], pair_y[train_pairs])
            teacher_loss = F.smooth_l1_loss(predicted_state[train_clips], standardized_teacher[train_clips])
            loss = pair_loss + args.teacher_weight * teacher_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            final_losses = {"total": float(loss.item()), "pair": float(pair_loss.item()), "teacher": float(teacher_loss.item())}
        model.eval()
        with torch.no_grad():
            embedding, _ = model.encode(x)
            probabilities = model.pair_logits(embedding, g, l, r).sigmoid().cpu()
        test_pairs = pair_folds == fold
        predictions[test_pairs] = probabilities[test_pairs]
        fold_reports.append({
            "fold": fold,
            "n": int(test_pairs.sum()),
            "metrics": metrics(
                np.asarray(targets[test_pairs].tolist()),
                np.asarray((probabilities[test_pairs] >= 0.5).tolist()),
            ),
            "final_train_losses": final_losses,
        })

    overall = metrics(np.asarray(targets.tolist()), np.asarray((predictions >= 0.5).tolist()))
    report = {
        "protocol": {
            "name": "local-token nonlinear temporal student with privileged 4D auxiliary supervision",
            "visual_encoder": "frozen DINOv2-large 16x16 patch tokens",
            "spatial_pool": f"{args.pool_side}x{args.pool_side}",
            "temporal_student": "4-slot cross-attention + bidirectional GRU",
            "teacher_descriptors": DESCRIPTOR_NAMES,
            "evaluation": f"{args.folds}-fold product-disjoint OOF",
            "epochs": args.epochs,
            "seed": args.seed,
            "inference": "RGB-only",
        },
        "coverage": {"unique_clips": len(clips), "d1_pairs": len(pairs)},
        "oof": overall,
        "folds": fold_reports,
        "ledger": [
            {**row, "probability": float(predictions[index])}
            for index, row in enumerate(pairs)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"protocol": report["protocol"], "coverage": report["coverage"], "oof": overall}, indent=2))


if __name__ == "__main__":
    main()
