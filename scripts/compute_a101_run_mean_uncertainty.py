"""Paired crossed seed/toy bootstrap of the mean single-run accuracy gain.

Uses only released predictions; no training or model selection is performed.
Seeds and toy clusters are independently sampled with replacement. The same
toy draw is applied to every sampled seed and to the deterministic baseline.
All pairs within each drawn toy are retained, with multiplicity, and accuracy
is pair-weighted. This is not the accuracy of averaged seed probabilities.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/confirmatory/assembly101_confirmatory_partmetric_37toys_680.json'
OUTPUT = ROOT / 'results/audit/assembly101_run_mean_uncertainty.json'
SEEDS = [53, 54, 55]
REPETITIONS = 20000
BOOTSTRAP_SEED = 20261001


def main():
    rows = json.loads(SOURCE.read_text(encoding='utf-8'))['ledger']
    assert len(rows) == 680 and len({r['id'] for r in rows}) == 680
    toys = sorted({r['toy_id'] for r in rows})
    assert len(toys) == 37
    targets = np.array([int(r['target']) for r in rows])
    assert np.bincount(targets).tolist() == [340, 340]
    raw = np.array([float(r['raw_patch_composite_probability']) for r in rows])
    probabilities = np.array([[float(r[f'partmetric_a101_seed_{seed}_probability'])
                               for r in rows] for seed in SEEDS])
    assert np.isfinite(probabilities).all() and np.isfinite(raw).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    baseline_correct = (raw >= .5) == targets
    correct = (probabilities >= .5) == targets[None, :]
    difference = correct.astype(float) - baseline_correct[None, :]
    cluster_indices = [np.array([i for i, r in enumerate(rows) if r['toy_id'] == toy])
                       for toy in toys]
    cluster_sizes = np.array([len(idx) for idx in cluster_indices])
    cluster_sums = np.stack([difference[:, idx].sum(axis=1) for idx in cluster_indices], axis=1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(REPETITIONS)
    for b in range(REPETITIONS):
        seed_draw = rng.integers(0, len(SEEDS), len(SEEDS))
        toy_draw = rng.integers(0, len(toys), len(toys))
        draws[b] = cluster_sums[np.ix_(seed_draw, toy_draw)].sum() / (len(SEEDS) * cluster_sizes[toy_draw].sum())
    ensemble_probability = probabilities.mean(axis=0)
    stored_ensemble = np.array([float(r['partmetric_a101_probability']) for r in rows])
    assert np.allclose(ensemble_probability, stored_ensemble, atol=1e-12)
    seed_accuracies = correct.mean(axis=1)
    result = {
        'estimand': 'mean single-run accuracy minus deterministic raw-patch accuracy',
        'source': SOURCE.relative_to(ROOT).as_posix(),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'n_pairs': len(rows), 'n_toys': len(toys), 'training_seeds': SEEDS,
        'threshold': 0.5, 'threshold_rule': 'probability >= threshold',
        'seed_accuracies': seed_accuracies.tolist(),
        'seed_gains': difference.mean(axis=1).tolist(),
        'raw_accuracy': float(baseline_correct.mean()),
        'mean_accuracy': float(seed_accuracies.mean()),
        'population_sd': float(seed_accuracies.std(ddof=0)),
        'mean_difference': float(difference.mean()),
        'ci95': np.quantile(draws, [.025, .975], method='linear').tolist(),
        'bootstrap': {'method': 'paired crossed seed/toy-cluster percentile bootstrap',
                      'repetitions': REPETITIONS, 'seed': BOOTSTRAP_SEED,
                      'pair_weighted': True, 'resample_seeds': True,
                      'shared_cluster_draw_across_seeds': True},
        'ensemble_accuracy_secondary': float(((ensemble_probability >= .5) == targets).mean()),
        'scope': 'Post-review uncertainty analysis of fixed predictions; conditional on observed seeds, toys, folds and training data. No retraining.'
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
