# Reproduction guide

This artifact contains source code, fixed protocols, per-question
prediction ledgers, compact audit summaries, and a SHA-256 release manifest. It
does not contain benchmark data, source videos, manual images, pretrained model
weights, or feature caches.

## 1. Create the environment

The reported runs used Python 3.10. Install a CUDA-compatible PyTorch build for
the host system, then install the remaining pinned dependency ranges:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## 2. Verify the compact release

The release audit rejects machine-specific paths, author identifiers, email
addresses, credentials, excluded data/model formats, cache directories, and
files larger than 5 MiB. It also validates local script imports and regenerates
`RELEASE_MANIFEST.json` with SHA-256 hashes:

```bash
python scripts/audit_release.py
git diff --exit-code RELEASE_MANIFEST.json
```

The second command should produce no diff in an unchanged checkout.
Git attributes preserve the original bytes used in the ledger hashes across
Windows and Unix checkouts.

## 3. Rebuild the manuscript numeric audit

Rebuild the manuscript summary and the Assembly101 seed/toy interval without
downloading datasets or model weights. The interval script requires NumPy.

```bash
python scripts/build_manuscript_numeric_summary.py
python scripts/compute_a101_run_mean_uncertainty.py
git diff --exit-code -- results/audit/manuscript_numeric_summary.json results/audit/assembly101_run_mean_uncertainty.json
```

The summary checks the PartMetric ledger hashes and recomputes T1 accuracy for
each seed by comparing predictions with the released answer keys. It then
recomputes the mean and population standard deviation. The seed-53 soft
transport ledger supports the separate T1 diagnostic.

The Assembly101 script reads the
[680-pair confirmation ledger](../results/confirmatory/assembly101_confirmatory_partmetric_37toys_680.json)
and draws seeds and toy clusters with replacement. The output
[`assembly101_run_mean_uncertainty.json`](../results/audit/assembly101_run_mean_uncertainty.json)
reports the paired interval for mean single-run accuracy against raw patches
and gives the fixed-ensemble accuracy separately.

## 4. Re-run feature extraction or experiments

Obtain IKEA-Bench/IMAW and Assembly101 from their official sources under their
original licenses. Pass local locations through each script's command-line
arguments; do not copy those assets into this repository. Inspect an entry
point before launching it:

```bash
python scripts/<entry-point>.py --help
```

The principal entry points are listed in the repository `README.md`. Frozen
confirmation choices and recorded execution deviations are in
`protocol/confirmatory_protocol.md` and
`protocol/confirmatory_deviations.md`.

Large generated files should remain in an external directory or under the
ignored local `work/` directory. The repository ignore rules cover datasets,
feature arrays, model weights, videos, images, archives, and common caches.

## 5. Artifact map

```text
README.md                    overview and claim boundary
requirements.txt            environment dependencies
protocol/                    fixed protocols and model manifests
scripts/                     extraction, experiment, and audit entry points
results/ledgers/             immutable per-question outputs
results/audit/               compact summaries and configuration records
results/confirmatory/        independent confirmation outputs
RELEASE_MANIFEST.json        file sizes and SHA-256 digests
```
