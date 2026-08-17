#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH="${IKEA_BENCH_ROOT:?Set IKEA_BENCH_ROOT to the IKEA-Bench repository}"
DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_IDS <<< "$DEVICES"
REV=ce19dc912ca5cd21c8a653c79e251e808ccabcd1
MODEL=openai/clip-vit-large-patch14-336
CACHE="${CLIP_FEATURE_ROOT:-$ROOT/work/clip_highres_d1/features}"
MODEL_CACHE="${HF_MODEL_CACHE:-$ROOT/work/clip_highres_d1/model_cache}"

mkdir -p "$CACHE" "$MODEL_CACHE" "$ROOT/logs" "$ROOT/results"
export PYTHONHASHSEED=0
"$PYTHON" - <<PY
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
name='$MODEL'; revision='$REV'; cache='$MODEL_CACHE'
CLIPImageProcessor.from_pretrained(name, revision=revision, cache_dir=cache)
CLIPVisionModelWithProjection.from_pretrained(name, revision=revision, cache_dir=cache)
PY

pids=()
count="${#GPU_IDS[@]}"
for index in "${!GPU_IDS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" "$PYTHON" \
    "$ROOT/scripts/extract_clip_highres_d1_features.py" \
    --benchmark-root "$BENCH" --cache-root "$CACHE" --model-cache "$MODEL_CACHE" \
    --model-name "$MODEL" --revision "$REV" --device cuda --batch-size 12 \
    --shard-index "$index" --shard-count "$count" \
    > "$ROOT/logs/clip_highres_shard_${index}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "$PYTHON" \
  "$ROOT/scripts/run_d1_temporal_controls.py" \
  --benchmark-root "$BENCH" --feature-cache "$CACHE" \
  --backbone "$MODEL@$REV" --pool-side 12 --frames 8 --device cuda \
  --repetitions 20000 --bootstrap-seed 20260911 \
  --output "$ROOT/results/clip_l14_336_d1_temporal_controls.json"
