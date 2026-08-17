# Paper figure gallery

This directory contains the license-safe subset of figures used by the anonymous
manuscript. Each published figure has a vector PDF, a high-resolution PNG for
web viewing, and a local regeneration source. Exact numerical plots are
deterministic; the PartMetric background is illustrative and contains no
numerical evidence.

## Backbone and token-definition sensitivity

![Backbone and token-definition sensitivity](fig_backbone_ladder.png)

The global-to-centroid gain is stable across DINOv2 scales, whereas neither
tested CLIP token definition establishes the same ordering. Regenerate with
`python make_backbone_ladder.py`.

## PartMetric training and inference

![PartMetric training and inference](fig_part_correspondence_method.png)

Training-only masks and part identities supervise local features; inference
uses RGB patches only. The generated, text-free background is documented in
`fig_method_prompt.md`; deterministic labels are applied by
`make_method_figure.py`.

## Label efficiency and raw-patch controls

![Label efficiency and raw-patch controls](fig_tmlr_efficiency_backbone.png)

Most PartMetric performance is reached with limited supervision, while the raw
composite captures most of the full gain. Regenerate with
`python make_efficiency_figure.py`.

## D1 stability

![D1 stability across seeds and held-out products](fig_d1_stability.png)

Every seed and product fold improves over clip-global. This script reads the
released `../results/audit/part_correspondence_full.json`; regenerate with
`python make_d1_stability.py`.

## License boundary

The main manuscript also contains qualitative or overview figures that embed
benchmark video frames or manual-image excerpts. They are intentionally omitted
from this public repository because third-party dataset assets remain under
their original licenses. This gallery therefore includes only generated artwork
and deterministic plots that can be redistributed with the code artifact.
