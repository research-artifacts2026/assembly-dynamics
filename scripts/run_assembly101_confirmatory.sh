#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
DATA="${A101_DATA_ROOT:-$ROOT/work/data_confirmatory}"
WORK="${A101_FEATURE_ROOT:-$ROOT/work/features_confirmatory}"
ANNOTATIONS="${A101_FINE_ANNOTATIONS:?Set A101_FINE_ANNOTATIONS to the directory containing train.csv, validation.csv, and test.csv}"
PRIVILEGED="${A101_HAND_BOX_ROOT:-$ROOT/work/hand_boxes_confirmatory}"
DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "$DEVICES"
MANIFEST="$ROOT/manifests/protocol_manifest_confirmatory_30toys_700.json"
PART_MANIFEST="$ROOT/manifests/protocol_manifest_confirmatory_partmetric_eligible.json"

mkdir -p "$DATA" "$WORK" "$PRIVILEGED" "$ROOT/logs" "$ROOT/results"
export PYTHONHASHSEED=0
"$PYTHON" "$ROOT/scripts/download_videos.py" --manifest "$MANIFEST" --data-root "$DATA"

pids=()
count="${#GPU_IDS[@]}"
for index in "${!GPU_IDS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" "$PYTHON" \
    "$ROOT/scripts/extract_manifest_features.py" \
    --manifest "$MANIFEST" --data-root "$DATA" --work-root "$WORK" \
    --model facebook/dinov2-large --batch-size 8 \
    --shard-index "$index" --shard-count "$count" \
    > "$ROOT/logs/confirmatory_features_shard_${index}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "$PYTHON" \
  "$ROOT/scripts/run_replication.py" \
  --manifest "$MANIFEST" --data-root "$DATA" --work-root "$WORK" \
  --model facebook/dinov2-large --batch-size 8 --bootstrap 20000 --seed 20260921 \
  --output "$ROOT/results/assembly101_confirmatory_dino_38toys_700.json"

CUDA_VISIBLE_DEVICES="${GPU_IDS[1]:-${GPU_IDS[0]}}" "$PYTHON" \
  "$ROOT/scripts/run_partmetric_a101.py" \
  --manifest "$PART_MANIFEST" --work-root "$WORK" \
  --annotation-root "$ANNOTATIONS" --privileged-root "$PRIVILEGED" \
  --output "$ROOT/results/assembly101_confirmatory_partmetric_37toys_680.json" \
  --epochs 6 --box-scale 1.25 --topk 16 --bootstrap 20000 \
  --seeds 53 54 55 --device cuda
