from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.models.hierarchical_mixture import HierarchicalBayesianMixtureRegression, HierarchicalPrior
from src.project_pipeline import load_and_prepare, summarize_model_results
from src.utils import save_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Model B: hierarchical Bayesian mixture regression on the diabetes data.')
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--n_iter', type=int, default=5000)
    parser.add_argument('--burn_in', type=int, default=2000)
    parser.add_argument('--thin', type=int, default=1)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--drop_duplicates', action='store_true')
    parser.add_argument('--restandardize', action='store_true')
    parser.add_argument('--init_method', choices=['kmeans', 'random'], default='kmeans')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, prepared = load_and_prepare(drop_duplicates=args.drop_duplicates, restandardize=args.restandardize)
    model = HierarchicalBayesianMixtureRegression(
        n_clusters=args.k,
        prior=HierarchicalPrior(),
        random_state=args.seed,
        init_method=args.init_method,
    )
    results = model.fit(prepared.X, prepared.y, n_iter=args.n_iter, burn_in=args.burn_in, thin=args.thin)
    summary = summarize_model_results(results, prepared, 'model_b', args.k, prepared.intercept_feature_columns)
    save_npz(
        ROOT / 'outputs' / 'chains' / f'model_b_k{args.k}_hierarchical_latents.npz',
        mu_samples=results.mu_samples,
        tau2_samples=results.tau2_samples,
    )
    print('Model B run complete.')
    print(summary)


if __name__ == '__main__':
    main()
