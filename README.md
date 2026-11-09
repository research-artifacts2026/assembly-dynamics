# Before Explicit Patch-Level Correspondence

This repository accompanies **Before Explicit Patch-Level Correspondence:
A Controlled Audit of Aggregation in Cross-View Assembly-State Matching**.
The paper and its review record are available on
[OpenReview](https://openreview.net/forum?id=kB1gGsmS7G).

The study compares four inputs to downstream classifiers.

1. Clip-global features summarize each clip.
2. Frame-centroid features add similarities between spatial averages of patch tokens.
3. The raw-patch composite compares sets of individual frozen patch tokens.
4. PartMetric adds a learned token selector and local metric trained with part annotations.

The release covers IKEA-Bench D1/T1, the initial and non-overlapping
Assembly101 replications, DINOv2-B/L controls, CLIP boundary tests, annotation
fractions, assignment ablations, and paired cluster-bootstrap analyses.

## Scope and data

The repository does **not** redistribute IKEA-Bench, IMAW, Assembly101 videos,
manual images, pretrained model weights, or cached visual features. Obtain those
assets under their original licenses and pass their locations through the
required command-line arguments. All experiment entry points use explicit paths;
no machine-specific path is embedded in this release.

The JSON files in `results/ledgers/` are immutable, per-question outputs used by
the paper audit. Compact aggregates are in `results/audit/`, and the independent
confirmation outputs are in `results/confirmatory/`.

## Visual overview

The public, license-safe figure gallery is in
[`paper_figures/`](paper_figures/). Each quantitative figure is generated from
released result files, and each figure includes a PDF/PNG output and its
regeneration source.

### 1. Controlled representation ladder

![Backbone and token-definition sensitivity](paper_figures/fig_backbone_ladder.png)

Frame-centroid features improve downstream D1 accuracy with both frozen
DINOv2 encoders. The gain is uncertain with the tested CLIP encoders.

### 2. Training-only part supervision

![PartMetric training and RGB-only inference](paper_figures/fig_part_correspondence_method.png)

Masks and within-product part identities supervise local features during
training. At test time, the matcher receives RGB-derived patch features only.

### 3. Annotation efficiency and matched raw-patch controls

![Annotation efficiency and raw-patch controls](paper_figures/fig_tmlr_efficiency_backbone.png)

Limited privileged labels recover most of the learned model's performance, but
the remaining improvement over the matched raw-patch control is small and
uncertain on IKEA-Bench.

### 4. Seed and held-out-product stability

![D1 stability across seeds and product folds](paper_figures/fig_d1_stability.png)

The complete PartMetric system improves over clip-global pooling for every
reported training seed and held-out product fold; this stability analysis does
not make it directly comparable to systems using different resources.

Figures containing benchmark video frames or manual-image excerpts are not
redistributed here; those source assets remain governed by their original
dataset licenses.

## Environment

The main runs used Python 3.10 and NVIDIA A6000 GPUs. A compatible environment
can be created with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Exact CUDA-enabled PyTorch installation depends on the host driver; install the
appropriate PyTorch wheel before the remaining requirements when necessary.

## Reproduce the numeric audit

These commands rebuild the manuscript summary and the Assembly101 run-mean
interval from released records. The interval script requires NumPy.

```bash
python scripts/build_manuscript_numeric_summary.py
python scripts/compute_a101_run_mean_uncertainty.py
git diff --exit-code -- results/audit/manuscript_numeric_summary.json results/audit/assembly101_run_mean_uncertainty.json
```

The summary computes T1 accuracy and population standard deviation from the
three per-question prediction ledgers. The
[T1 evidence index](results/audit/t1_partmetric_multiseed.json) lists their
paths and SHA-256 digests. The Assembly101 script compares the mean accuracy
across three PartMetric training runs with the deterministic raw-patch baseline.
Its seed/toy-cluster interval is separate from the result for the
probability-averaged ensemble.

See [`docs/reproduction.md`](docs/reproduction.md) for the complete artifact
layout, integrity checks, required external assets, and reproduction workflow.

## Main entry points

- `scripts/run_d1_temporal_controls.py`: clip-global, frame-statistic, DTW,
  ViSiL-style, and raw patch-set controls.
- `scripts/run_d1_raw_all_tokens.py`: raw all-token correspondence factorial.
- `scripts/run_d1_part_metric_probe.py`: training-only supervised PartMetric.
- `scripts/run_d1_partmetric_tmlr_ablation.py`: label fractions, foreground,
  assignment, and learned/raw factorial.
- `scripts/run_t1_raw_patchset_controls.py` and
  `scripts/run_t1_part_metric_probe.py`: video-to-manual boundary tests.
- `scripts/prepare_assembly101_manifest.py`, `scripts/run_replication.py`, and
  `scripts/run_partmetric_a101.py`: Assembly101 replication and supervised
  adaptation.
- `scripts/compute_representation_ladder_contrasts.py`: planned paired
  uncertainty comparisons.

Experiment entry points expose their options with `python scripts/<name>.py --help`.
The frozen confirmation protocol and execution deviations are documented under
`protocol/`.

## Claim boundary

On IKEA-Bench D1, adding frame-centroid similarities recovers most of the
observed accuracy gain from clip-global features to the raw-patch composite with
either frozen DINOv2 encoder. The inputs also differ in token source and
summary statistics, so the role of aggregation timing remains unresolved.
The tested CLIP and video-to-manual comparisons leave broader transfer uncertain.

## License

Code is released under the Apache License 2.0. Dataset assets, annotations,
pretrained weights, and benchmark materials remain under their original terms.
