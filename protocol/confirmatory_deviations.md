# Confirmatory execution deviations (2026-08-14)

The locked protocol is `confirmatory_protocol_20260814.md`. The following
execution events are recorded without changing the frozen primary questions or
outcome definitions.

1. The first launches stopped before feature extraction because the system
   Python loaded an incompatible user NumPy installation. Both pipelines were
   restarted with the existing pinned dependency directory on the same server.
   The stopped launches produced no model result.
2. The frozen 38-toy Assembly101 manifest contains one sequence for which the
   official `AssemblyPoses.zip` archive has no hand-box JSON. The primary
   supervision-free evaluation remains unchanged at 38 toys and 700 questions.
3. Before PartMetric training or prediction, the secondary supervised analysis
   was restricted by annotation-file availability and deterministically balanced
   by a fixed SHA-256 rank over pair IDs. This yields 37 toys, 74 videos, 740
   clips, and 680 questions (340 per class). Raw patch and PartMetric predictions
   use exactly this same derived ledger.

The derived manifest records the unavailable sequence, its parent-manifest
digest, the eligibility rule, and the balancing tag. No source video, extracted
frame, feature cache, or model weight is redistributed in the compact package.
