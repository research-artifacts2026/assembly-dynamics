# Figure 2 specification

- **Class:** concept/method detail with real illustrative inputs.
- **Role:** explain the privileged PartMetric extension from Figure 1.
- **Core conclusion:** PartMetric is a secondary training-time extension: masks and within-product part identities learn a selector and projector, while inference remains RGB-only.
- **Hero visual:** the Figure 1 `PartMetric*` branch expanded into one training row and one inference row.
- **Inputs:** the same audited D1 frame pair used to illustrate Figure 1.
- **Layout:** five-step privileged training pipeline above; six-step visual-only inference pipeline below.
- **Backend:** deterministic vector labels and diagrams with real raster examples.
- **Evidence status:** input images are real; mask overlays, token grids, embeddings, and similarity matrix are schematic.
- **Reviewer risk:** readers may overinterpret the extension as the primary source of gain; the caption explicitly states its limited marginal role.
