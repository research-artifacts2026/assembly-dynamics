# Locked confirmatory protocol (2026-08-14)

This protocol was fixed before extracting new model features or inspecting new
subset outcomes. Source videos, model weights, and feature caches are excluded
from the distributable artifact.

## High-resolution non-DINO control

- Dataset: the existing 350-question IKEA-Bench D1 ledger.
- Frozen encoder: `openai/clip-vit-large-patch14-336` at revision
  `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`.
- Token definition: normalized visual projection of the final hidden patch
  tokens before applying the CLS-only post-layer normalization.
- Native grid: 24x24; evaluation grid: 12x12 adaptive spatial pooling.
- Shared controls: eight sampled frames, five product-disjoint folds, the same
  fold-local L2 logistic classifier, and the existing temporal-control code.
- Primary contrast: frame centroid minus clip global.
- Secondary contrast: raw patch composite minus frame centroid.
- Uncertainty: 20,000 product-cluster bootstrap replicates. The full existing
  temporal-control family remains visible; no token-layer search is permitted.

## Independent Assembly101 subset

- Exclusion: every toy in `protocol_manifest_30toys_700.json`.
- Selection: deterministic lowest download bytes per eligible segment after
  exclusion, subject to at least 30 toys, 700 balanced questions, and a 48 GiB
  cap. The frozen rule selected 38 toys because the first 30 did not supply 350
  eligible adjacent-segment negatives.
- Pair construction: the same fixed-view, synchronized positive and adjacent-
  segment negative definitions as the first external replication.
- Evaluation: frozen DINOv2-L, eight frames, five toy-ID-disjoint folds, and
  20,000 toy-cluster bootstrap replicates.
- Primary contrast: frame centroid minus clip global.
- Secondary contrast: raw patch composite minus frame centroid.
- Privileged secondary analysis: PartMetric-A101 with seeds 53, 54, and 55,
  training-only hand boxes and active-object nouns, and RGB-only inference.
- No subset, hyperparameter, feature definition, or contrast will be changed
  after outcomes are inspected.
