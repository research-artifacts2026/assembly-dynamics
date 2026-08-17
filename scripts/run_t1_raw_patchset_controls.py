#!/usr/bin/env python3
"""Deterministic T1 controls for delayed pooling and raw patch-set matching."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from audit_oracle_coverage import video_id
from run_d1_oracle import fit_logistic, product_fold
from run_d1_patch_temporal_student import load_clip
from run_t1_oracle import pairwise_training_rows
from run_t1_part_metric_probe import load_manual, raw_features


METHODS = (
    "global",
    "frame_centroid",
    "raw_nearest",
    "raw_hungarian",
    "raw_no_assignment",
    "raw_composite",
)


def temporal_summary(values: torch.Tensor) -> np.ndarray:
    return np.asarray(
        [
            float(values.mean()),
            float(values.std()),
            float(values[0]),
            float(values[-1]),
            float(values[-1] - values[0]),
        ],
        dtype=np.float64,
    )


def patchset_features(video: torch.Tensor, manual: torch.Tensor) -> dict[str, np.ndarray]:
    """Match every video frame to one manual token set using raw frozen tokens."""
    hungarian_scores, nearest_scores, centroid_scores = [], [], []
    for frame in video:
        similarity = frame @ manual.T
        rows, columns = linear_sum_assignment(-similarity.numpy())
        hungarian_scores.append(similarity[rows, columns].mean())
        nearest_scores.append(
            0.5 * (similarity.max(1).values.mean() + similarity.max(0).values.mean())
        )
        centroid_scores.append(
            F.cosine_similarity(frame.mean(0).unsqueeze(0), manual.mean(0).unsqueeze(0)).squeeze(0)
        )

    hungarian = temporal_summary(torch.stack(hungarian_scores))
    nearest = temporal_summary(torch.stack(nearest_scores))
    centroid = temporal_summary(torch.stack(centroid_scores))

    all_similarity = video.reshape(-1, video.shape[-1]) @ manual.T
    video_best = all_similarity.max(1).values
    manual_best = all_similarity.max(0).values
    clip_nearest = np.asarray(
        [
            float(video_best.mean()),
            float(manual_best.mean()),
            float(torch.cat((video_best, manual_best)).std()),
        ],
        dtype=np.float64,
    )
    return {
        "frame_centroid": centroid,
        "raw_nearest": nearest,
        "raw_hungarian": hungarian,
        "raw_no_assignment": np.concatenate((nearest, centroid)),
        "raw_composite": np.concatenate((hungarian, centroid[:2], clip_nearest)),
    }


def accuracy(rows: list[dict], prediction_key: str) -> dict:
    correct = sum(row[prediction_key] == row["answer"] for row in rows)
    return {"n": len(rows), "correct": correct, "accuracy": correct / max(1, len(rows))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--benchmark-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pool-side", type=int, default=8)
    args = parser.parse_args()

    data_root = (args.benchmark_root / "data").resolve()
    benchmark = json.loads((data_root / "qa_benchmark.json").read_text())
    videos, manuals, questions = {}, {}, []
    for question in benchmark:
        if question.get("task") != "step_recognition":
            continue
        vid = video_id(question["metadata"]["video_id"])
        paths = question["video_frames"]
        video_key = (vid, tuple(paths))
        if video_key not in videos:
            patch, global_blocks = load_clip(
                paths, data_root, args.benchmark_cache, 8, args.pool_side
            )
            videos[video_key] = {"patches": patch, "globals": global_blocks}
        options = []
        for option in question["options"]:
            manual_key = option["image"]
            if manual_key not in manuals:
                patch, global_feature = load_manual(
                    manual_key, data_root, args.benchmark_cache, args.pool_side
                )
                manuals[manual_key] = {"patches": patch, "global": global_feature}
            options.append(
                {
                    "label": option["label"],
                    "manual": manual_key,
                    "target": int(option["label"] == question["answer"]),
                }
            )
        questions.append(
            {
                "id": question["id"],
                "product": question["product"],
                "answer": question["answer"],
                "fold": product_fold(question["product"], args.folds),
                "video": video_key,
                "options": options,
            }
        )

    video_keys, manual_keys = list(videos), list(manuals)
    video_index = {key: index for index, key in enumerate(video_keys)}
    manual_index = {key: index for index, key in enumerate(manual_keys)}
    video_patch = F.normalize(
        torch.stack([videos[key]["patches"] for key in video_keys]).float(), dim=-1
    )
    video_global = torch.stack([videos[key]["globals"] for key in video_keys])
    manual_patch = F.normalize(
        torch.stack([manuals[key]["patches"] for key in manual_keys]).float(), dim=-1
    )
    manual_global = torch.stack([manuals[key]["global"] for key in manual_keys])

    for row in questions:
        video_id_ = video_index[row["video"]]
        for option in row["options"]:
            manual_id = manual_index[option["manual"]]
            global_feature = raw_features(video_global[video_id_], manual_global[manual_id])
            local = patchset_features(video_patch[video_id_], manual_patch[manual_id])
            option["features"] = {"global": global_feature}
            for name, values in local.items():
                option["features"][name] = np.concatenate((global_feature, values))

    fold_reports = []
    for fold in range(args.folds):
        train_questions = [row for row in questions if row["fold"] != fold]
        test_questions = [row for row in questions if row["fold"] == fold]
        fold_row = {"fold": fold, "n": len(test_questions)}
        for name in METHODS:
            prepared_train = [
                {
                    **row,
                    "options": [
                        {**option, "features": option["features"][name].tolist()}
                        for option in row["options"]
                    ],
                }
                for row in train_questions
            ]
            dimension = len(prepared_train[0]["options"][0]["features"])
            train_x, train_y = pairwise_training_rows(prepared_train, dimension)
            classifier = fit_logistic(train_x, train_y, l2=0.1)
            weights = classifier["weights"][1:] / classifier["std"]
            for row in test_questions:
                for option in row["options"]:
                    option[f"{name}_score"] = float(option["features"][name] @ weights)
                row[f"{name}_prediction"] = max(
                    row["options"], key=lambda option: option[f"{name}_score"]
                )["label"]
            fold_row[name] = accuracy(test_questions, f"{name}_prediction")
        fold_reports.append(fold_row)

    scores = {name: accuracy(questions, f"{name}_prediction") for name in METHODS}
    for row in questions:
        row["video"] = [row["video"][0], list(row["video"][1])]
        for option in row["options"]:
            option.pop("features")
    report = {
        "protocol": {
            "name": "T1 delayed-pooling and raw patch-set controls",
            "evaluation": "five-fold product-disjoint out-of-fold pairwise ranker",
            "visual_encoder": "frozen DINOv2-L",
            "privileged_supervision": "none",
            "inference": "RGB video and candidate manual diagrams",
            "pool_side": args.pool_side,
            "temporal_frames": 8,
        },
        "coverage": {
            "questions": len(questions),
            "unique_video_clips": len(videos),
            "unique_manual_images": len(manuals),
        },
        "scores": scores,
        "folds": fold_reports,
        "ledger": questions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"protocol": report["protocol"], "coverage": report["coverage"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
