#!/usr/bin/env python3
"""Transfer the learned part metric to T1 video-to-manual ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from audit_oracle_coverage import video_id
from run_d1_oracle import fit_logistic, product_fold
from run_d1_part_metric_probe import PartMetric, build_part_data, train_metric
from run_d1_patch_temporal_student import load_clip, set_seed, spatial_pool
from run_t1_oracle import pairwise_training_rows


def load_manual(relative: str, data_root: Path, cache_root: Path, pool_side: int):
    path = (data_root / relative).resolve()
    digest = hashlib.sha1(str(path).encode()).hexdigest()
    payload = torch.load(cache_root / f"{digest}.pt", map_location="cpu", weights_only=True)
    return spatial_pool(payload["patches"], pool_side).half(), F.normalize(payload["global"].float(), dim=-1).half()


def video_manual_features(video: torch.Tensor, video_fg: torch.Tensor, manual: torch.Tensor, manual_fg: torch.Tensor, topk: int = 16):
    manual_indices = manual_fg.topk(topk).indices
    selected_manual = manual[manual_indices]
    frame_scores, frame_means = [], []
    for time in range(video.shape[0]):
        video_indices = video_fg[time].topk(topk).indices
        selected_video = video[time, video_indices]
        similarity = selected_video @ selected_manual.T
        rows, columns = linear_sum_assignment(-np.asarray(similarity.tolist()))
        row_index = torch.tensor(rows.tolist(), dtype=torch.long)
        column_index = torch.tensor(columns.tolist(), dtype=torch.long)
        frame_scores.append(similarity[row_index, column_index].mean())
        frame_means.append(F.cosine_similarity(selected_video.mean(0).unsqueeze(0), selected_manual.mean(0).unsqueeze(0)).squeeze(0))
    scores, means = torch.stack(frame_scores), torch.stack(frame_means)
    all_video = video.reshape(-1, video.shape[-1])
    similarity = all_video @ selected_manual.T
    video_best, manual_best = similarity.max(1).values, similarity.max(0).values
    return np.asarray([
        float(scores.mean()), float(scores.std()), float(scores[0]), float(scores[-1]), float(scores[-1] - scores[0]),
        float(means.mean()), float(means.std()), float(video_best.mean()), float(manual_best.mean()),
        float(torch.cat((video_best, manual_best)).std()),
    ])


def raw_features(video_blocks: torch.Tensor, manual: torch.Tensor) -> np.ndarray:
    repeated = manual.float().unsqueeze(0).expand_as(video_blocks)
    cosine = (video_blocks.float() * repeated).sum(-1)
    difference = (video_blocks.float() - repeated).flatten()
    return np.asarray([*cosine.tolist(), float(difference.abs().mean()), float(difference.norm())])


def accuracy(rows: list[dict], key: str) -> dict:
    return {"n": len(rows), "correct": sum(row[key] == row["answer"] for row in rows),
            "accuracy": sum(row[key] == row["answer"] for row in rows) / max(1, len(rows))}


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
            options.append({"label": option["label"], "manual": manual_key,
                            "target": int(option["label"] == question["answer"])})
        questions.append({"id": question["id"], "product": question["product"], "answer": question["answer"],
                          "fold": product_fold(question["product"], args.folds), "video": video_key, "options": options})

    video_keys, manual_keys = list(videos), list(manuals)
    video_index, manual_index = {key: i for i, key in enumerate(video_keys)}, {key: i for i, key in enumerate(manual_keys)}
    video_patch = torch.stack([videos[key]["patches"] for key in video_keys])
    video_global = torch.stack([videos[key]["globals"] for key in video_keys])
    manual_patch = torch.stack([manuals[key]["patches"] for key in manual_keys])
    manual_global = torch.stack([manuals[key]["global"] for key in manual_keys])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fold_reports = []

    for fold in range(args.folds):
        set_seed(args.seed + fold)
        model = PartMetric(video_patch.shape[-1]).to(device)
        train_report = train_metric(model, frame_x, frame_labels, frame_folds, instance_x, instance_folds, records,
                                    fold, device, args.epochs, args.seed + fold)
        model.eval()
        with torch.no_grad():
            flat_video = video_patch.reshape(-1, video_patch.shape[-1]).to(device)
            projected_video = model.embed(flat_video).reshape(*video_patch.shape[:-1], -1).cpu()
            foreground_video = model.foreground(flat_video.float()).sigmoid().reshape(*video_patch.shape[:-1]).cpu()
            flat_manual = manual_patch.reshape(-1, manual_patch.shape[-1]).to(device)
            projected_manual = model.embed(flat_manual).reshape(*manual_patch.shape[:-1], -1).cpu()
            foreground_manual = model.foreground(flat_manual.float()).sigmoid().reshape(*manual_patch.shape[:-1]).cpu()

        for row in questions:
            v = video_index[row["video"]]
            for option in row["options"]:
                m = manual_index[option["manual"]]
                raw = raw_features(video_global[v], manual_global[m])
                part = video_manual_features(projected_video[v], foreground_video[v], projected_manual[m], foreground_manual[m])
                option["fold_features"] = {"raw": raw, "part": part, "fused": np.concatenate((raw, part))}
        train_questions = [row for row in questions if row["fold"] != fold]
        test_questions = [row for row in questions if row["fold"] == fold]
        fold_row = {"fold": fold, "n": len(test_questions), "pretrain": train_report}
        for name in ("raw", "part", "fused"):
            prepared_train = [{**row, "options": [{**option, "features": option["fold_features"][name].tolist()}
                                                   for option in row["options"]]} for row in train_questions]
            dimension = len(prepared_train[0]["options"][0]["features"])
            train_x, train_y = pairwise_training_rows(prepared_train, dimension)
            classifier = fit_logistic(train_x, train_y, l2=0.1)
            weights = classifier["weights"][1:] / classifier["std"]
            for row in test_questions:
                for option in row["options"]:
                    option[f"{name}_score"] = float(option["fold_features"][name] @ weights)
                row[f"{name}_prediction"] = max(row["options"], key=lambda option: option[f"{name}_score"])["label"]
            fold_row[name] = accuracy(test_questions, f"{name}_prediction")
        fold_reports.append(fold_row)

    scores = {name: accuracy(questions, f"{name}_prediction") for name in ("raw", "part", "fused")}
    report = {
        "protocol": {"name": "T1 transfer of mask-supervised part metric", "evaluation": "5-fold product-disjoint OOF",
                     "privileged_training": "held-out product fold excluded", "inference": "RGB video + manual diagram",
                     "epochs": args.epochs, "seed": args.seed},
        "coverage": {"privileged_frames": len(frame_x), "privileged_instances": len(instance_x),
                     "questions": len(questions), "unique_video_clips": len(videos), "unique_manual_images": len(manuals)},
        "scores": scores, "delta_fused_vs_raw": scores["fused"]["accuracy"] - scores["raw"]["accuracy"],
        "folds": fold_reports,
        "ledger": questions,
    }
    for row in report["ledger"]:
        for option in row["options"]:
            option.pop("fold_features", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({key: report[key] for key in ("protocol", "coverage", "scores", "delta_fused_vs_raw")}, indent=2))


if __name__ == "__main__":
    main()
