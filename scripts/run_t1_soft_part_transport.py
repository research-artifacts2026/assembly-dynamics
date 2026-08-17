#!/usr/bin/env python3
"""Product-disjoint T1 probe with part pretraining and soft cross-depiction transport."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_oracle_coverage import video_id
from run_d1_oracle import product_fold
from run_d1_part_metric_probe import PartMetric, build_part_data, train_metric
from run_d1_patch_temporal_student import load_clip, set_seed
from run_t1_part_metric_probe import load_manual, raw_features, video_manual_features


class CrossDepictionTransport(nn.Module):
    """Residual modality adapters plus differentiable bidirectional matching."""

    def __init__(self, width: int = 128, temperature: float = 0.07):
        super().__init__()
        self.video_adapter = nn.Linear(width, width, bias=False)
        self.manual_adapter = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.video_adapter.weight)
        nn.init.zeros_(self.manual_adapter.weight)
        self.log_temperature = nn.Parameter(torch.tensor(float(np.log(temperature))))
        self.rank_weight = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.rank_bias = nn.Parameter(torch.zeros(()))

    def adapt_video(self, value: torch.Tensor) -> torch.Tensor:
        return F.normalize(value + self.video_adapter(value), dim=-1)

    def adapt_manual(self, value: torch.Tensor) -> torch.Tensor:
        return F.normalize(value + self.manual_adapter(value), dim=-1)

    def forward(
        self,
        video: torch.Tensor,
        video_fg: torch.Tensor,
        manual: torch.Tensor,
        manual_fg: torch.Tensor,
        raw_similarity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score B candidate pairs; video is BxTxPxD and manual is BxPxD."""
        video = self.adapt_video(video)
        manual = self.adapt_manual(manual)
        similarity = torch.einsum("btpd,bqd->btpq", video, manual)
        temperature = self.log_temperature.exp().clamp(0.02, 0.5)
        row = temperature * torch.logsumexp(similarity / temperature, dim=-1)
        col = temperature * torch.logsumexp(similarity / temperature, dim=-2)
        row = row - temperature * np.log(similarity.shape[-1])
        col = col - temperature * np.log(similarity.shape[-2])
        video_weight = F.softmax(video_fg, dim=-1)
        manual_weight = F.softmax(manual_fg, dim=-1)
        row_score = (row * video_weight).sum(-1).mean(-1)
        col_score = (col * manual_weight[:, None, :]).sum(-1).mean(-1)
        part_score = 0.5 * (row_score + col_score)
        features = torch.stack((raw_similarity, part_score), dim=-1)
        return features @ self.rank_weight + self.rank_bias, part_score


def prepare_questions(args):
    data_root = (args.benchmark_root / "data").resolve()
    benchmark = json.loads((data_root / "qa_benchmark.json").read_text())
    videos, manuals, questions = {}, {}, []
    for question in benchmark:
        if question.get("task") != "step_recognition":
            continue
        vid, paths = video_id(question["metadata"]["video_id"]), question["video_frames"]
        video_key = (vid, tuple(paths))
        if video_key not in videos:
            patch, global_blocks = load_clip(paths, data_root, args.benchmark_cache, 8, args.pool_side)
            videos[video_key] = {"patches": patch, "globals": global_blocks}
        options = []
        for option in question["options"]:
            manual_key = option["image"]
            if manual_key not in manuals:
                patch, global_feature = load_manual(manual_key, data_root, args.benchmark_cache, args.pool_side)
                manuals[manual_key] = {"patches": patch, "global": global_feature}
            options.append({
                "label": option["label"],
                "manual": manual_key,
                "target": int(option["label"] == question["answer"]),
            })
        questions.append({
            "id": question["id"],
            "product": question["product"],
            "answer": question["answer"],
            "fold": product_fold(question["product"], args.folds),
            "video": video_key,
            "options": options,
        })
    return videos, manuals, questions


def question_batch(rows, video_index, manual_index, video_global, manual_global, device):
    video_ids, manual_ids, raw_scores, targets, counts = [], [], [], [], []
    for row in rows:
        v = video_index[row["video"]]
        counts.append(len(row["options"]))
        targets.append(next(i for i, option in enumerate(row["options"]) if option["target"]))
        for option in row["options"]:
            m = manual_index[option["manual"]]
            video_ids.append(v)
            manual_ids.append(m)
            raw_scores.append(float((video_global[v].float() * manual_global[m].float()).sum(-1).mean()))
    return (
        torch.tensor(video_ids, dtype=torch.long, device=device),
        torch.tensor(manual_ids, dtype=torch.long, device=device),
        torch.tensor(raw_scores, dtype=torch.float32, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
        counts,
    )


def grouped_cross_entropy(scores: torch.Tensor, targets: torch.Tensor, counts: list[int]) -> torch.Tensor:
    losses, offset = [], 0
    for target, count in zip(targets, counts):
        losses.append(F.cross_entropy(scores[offset:offset + count].unsqueeze(0), target.unsqueeze(0)))
        offset += count
    return torch.stack(losses).mean()


def evaluate(rows, scorer, tensors, indices, globals_, device):
    projected_video, video_fg, projected_manual, manual_fg = tensors
    video_index, manual_index = indices
    video_global, manual_global = globals_
    ledger = []
    scorer.eval()
    with torch.no_grad():
        for row in rows:
            vids, mids, raw, _, counts = question_batch(
                [row], video_index, manual_index, video_global, manual_global, device
            )
            scores, part = scorer(
                projected_video[vids], video_fg[vids], projected_manual[mids], manual_fg[mids], raw
            )
            probabilities = scores.softmax(0).cpu().tolist()
            prediction = row["options"][int(scores.argmax())]["label"]
            ledger.append({
                "id": row["id"],
                "product": row["product"],
                "fold": row["fold"],
                "answer": row["answer"],
                "prediction": prediction,
                "correct": prediction == row["answer"],
                "options": [
                    {
                        "label": option["label"],
                        "manual": option["manual"],
                        "target": option["target"],
                        "probability": float(probabilities[i]),
                        "score": float(scores[i].cpu()),
                        "part_score": float(part[i].cpu()),
                        "raw_score": float(raw[i].cpu()),
                    }
                    for i, option in enumerate(row["options"])
                ],
            })
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--keyframes-root", type=Path, required=True)
    parser.add_argument("--keyframe-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--part-epochs", type=int, default=6)
    parser.add_argument("--adapter-epochs", type=int, default=40)
    parser.add_argument("--batch-questions", type=int, default=16)
    parser.add_argument("--pool-side", type=int, default=8)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    annotations = json.loads(args.annotations.read_text())
    frame_x, frame_labels, frame_folds, instance_x, instance_folds, records = build_part_data(
        annotations, args.keyframes_root, args.keyframe_cache, args.pool_side, args.folds
    )
    videos, manuals, questions = prepare_questions(args)
    video_keys, manual_keys = list(videos), list(manuals)
    video_index = {key: i for i, key in enumerate(video_keys)}
    manual_index = {key: i for i, key in enumerate(manual_keys)}
    video_patch = torch.stack([videos[key]["patches"] for key in video_keys])
    video_global = torch.stack([videos[key]["globals"] for key in video_keys])
    manual_patch = torch.stack([manuals[key]["patches"] for key in manual_keys])
    manual_global = torch.stack([manuals[key]["global"] for key in manual_keys])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fold_reports, ledger = [], []

    for fold in range(args.folds):
        set_seed(args.seed + fold)
        metric = PartMetric(video_patch.shape[-1]).to(device)
        pretrain = train_metric(
            metric, frame_x, frame_labels, frame_folds, instance_x, instance_folds,
            records, fold, device, args.part_epochs, args.seed + fold
        )
        metric.eval()
        with torch.no_grad():
            flat_video = video_patch.reshape(-1, video_patch.shape[-1]).to(device)
            projected_video = metric.embed(flat_video).reshape(*video_patch.shape[:-1], -1)
            video_fg = metric.foreground(flat_video.float()).reshape(*video_patch.shape[:-1])
            flat_manual = manual_patch.reshape(-1, manual_patch.shape[-1]).to(device)
            projected_manual = metric.embed(flat_manual).reshape(*manual_patch.shape[:-1], -1)
            manual_fg = metric.foreground(flat_manual.float()).reshape(*manual_patch.shape[:-1])

        scorer = CrossDepictionTransport(projected_video.shape[-1]).to(device)
        optimizer = torch.optim.AdamW(scorer.parameters(), lr=2e-4, weight_decay=1e-3)
        train_rows = [row for row in questions if row["fold"] != fold]
        test_rows = [row for row in questions if row["fold"] == fold]
        final_loss = None
        for epoch in range(args.adapter_epochs):
            scorer.train()
            generator = np.random.default_rng(args.seed + fold * 1000 + epoch)
            order = generator.permutation(len(train_rows))
            for start in range(0, len(order), args.batch_questions):
                batch = [train_rows[int(i)] for i in order[start:start + args.batch_questions]]
                vids, mids, raw, targets, counts = question_batch(
                    batch, video_index, manual_index, video_global, manual_global, device
                )
                scores, _ = scorer(
                    projected_video[vids], video_fg[vids], projected_manual[mids], manual_fg[mids], raw
                )
                loss = grouped_cross_entropy(scores, targets, counts)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 2.0)
                optimizer.step()
                final_loss = float(loss.item())

        fold_ledger = evaluate(
            test_rows, scorer,
            (projected_video, video_fg, projected_manual, manual_fg),
            (video_index, manual_index), (video_global, manual_global), device,
        )
        ledger.extend(fold_ledger)
        fold_reports.append({
            "fold": fold,
            "n": len(fold_ledger),
            "accuracy": sum(row["correct"] for row in fold_ledger) / max(1, len(fold_ledger)),
            "part_pretraining": pretrain,
            "final_adapter_loss": final_loss,
            "temperature": float(scorer.log_temperature.exp().detach().cpu()),
            "rank_weight": scorer.rank_weight.detach().cpu().tolist(),
        })

    accuracy = sum(row["correct"] for row in ledger) / max(1, len(ledger))
    report = {
        "protocol": {
            "name": "Part-pretrained residual cross-depiction soft transport",
            "evaluation": "five-fold product-disjoint out-of-fold",
            "privileged_pretraining": "IMAW masks and within-product part identities; held-out fold excluded",
            "task_training": "T1 questions from non-held-out products only",
            "inference": "RGB video and candidate manual diagrams",
            "seed": args.seed,
            "part_epochs": args.part_epochs,
            "adapter_epochs": args.adapter_epochs,
        },
        "coverage": {
            "privileged_frames": len(frame_x),
            "privileged_instances": len(instance_x),
            "questions": len(questions),
            "unique_video_clips": len(videos),
            "unique_manual_images": len(manuals),
        },
        "score": {"n": len(ledger), "accuracy": accuracy},
        "folds": fold_reports,
        "ledger": ledger,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "score", "folds")}, indent=2))


if __name__ == "__main__":
    main()
