# Public paper-figure release plan

## Backbone ladder

- Class: evidence-result.
- Role: result summary and cross-backbone boundary.
- Message: delayed aggregation helps both DINOv2 scales, while the tested CLIP
  token definitions do not establish the same ordering.
- Backend: deterministic plot.
- Source: `make_backbone_ladder.py`.
- Evidence status: exact-data.
- Reviewer risk: do not interpret the CLIP boundary as proof that CLIP patches
  contain no useful local information.

## PartMetric method

- Class: concept-method.
- Role: method detail.
- Message: privileged masks and part identities are training-only; inference is
  RGB-only.
- Backend: generated background with deterministic label overlay.
- Source: `fig_method_prompt.md`, `fig_method_background.png`, and
  `make_method_figure.py`.
- Evidence status: illustrative-only.
- Reviewer risk: do not present PartMetric as the dominant source of gain.

## Label efficiency

- Class: evidence-result.
- Role: ablation.
- Message: limited labels recover most performance, while the residual over the
  raw composite is uncertain.
- Backend: deterministic plot.
- Source: `make_efficiency_figure.py`.
- Evidence status: exact-data.
- Reviewer risk: the four fractions are not a calibrated annotation-cost curve.

## D1 stability

- Class: evidence-result.
- Role: stability analysis.
- Message: the privileged extension improves over clip-global for every seed
  and held-out product fold.
- Backend: deterministic plot.
- Source: `make_d1_stability.py` and
  `../results/audit/part_correspondence_full.json`.
- Evidence status: exact-data.
- Reviewer risk: fold sizes differ, so the unweighted fold average is not the
  headline accuracy.

## Exclusions

`fig_representation_ladder`, `fig_d1_qualitative`, and `fig_t1_qualitative`
embed third-party video or manual excerpts and are excluded from the public
repository. The backbone ladder is the lead gallery image so the public visual
emphasis matches the paper's controlled-attribution claim.
