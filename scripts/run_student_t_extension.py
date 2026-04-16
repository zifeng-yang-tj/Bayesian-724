from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.models.student_t_mixture import BayesianStudentTMixtureRegression, StudentTPrior
from src.project_pipeline import load_and_prepare, summarize_model_results
from src.diagnostics import summarize_chain
from src.utils import save_json, save_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the hierarchical Student-t robust mixture regression extension on the diabetes data.')
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--n_iter', type=int, default=5000)
    parser.add_argument('--burn_in', type=int, default=2000)
    parser.add_argument('--thin', type=int, default=1)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--drop_duplicates', action='store_true')
    parser.add_argument('--restandardize', action='store_true')
    parser.add_argument('--init_method', choices=['kmeans', 'random'], default='kmeans')
    parser.add_argument('--nu_init', type=float, default=8.0)
    parser.add_argument('--nu_proposal_scale', type=float, default=0.15)
    parser.add_argument('--nu_prior_rate', type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, prepared = load_and_prepare(drop_duplicates=args.drop_duplicates, restandardize=args.restandardize)
    model = BayesianStudentTMixtureRegression(
        n_clusters=args.k,
        prior=StudentTPrior(
            nu_init=args.nu_init,
            nu_proposal_scale=args.nu_proposal_scale,
            nu_prior_rate=args.nu_prior_rate,
        ),
        random_state=args.seed,
        init_method=args.init_method,
    )
    results = model.fit(prepared.X, prepared.y, n_iter=args.n_iter, burn_in=args.burn_in, thin=args.thin)
    summary = summarize_model_results(results, prepared, 'model_student_t', args.k, prepared.intercept_feature_columns)
    summary['prior_structure'] = 'hierarchical_beta_with_student_t_errors'
    summary['nu_summary'] = summarize_chain(results.nu_samples)
    summary['nu_acceptance_rate'] = results.nu_acceptance_rate
    save_json(summary, ROOT / 'outputs' / 'tables' / f'model_student_t_k{args.k}_summary.json')
    save_npz(
        ROOT / 'outputs' / 'chains' / f'model_student_t_k{args.k}_nu_samples.npz',
        nu_samples=results.nu_samples,
    )
    save_npz(
        ROOT / 'outputs' / 'chains' / f'model_student_t_k{args.k}_hierarchical_latents.npz',
        mu_samples=results.mu_samples,
        tau2_samples=results.tau2_samples,
    )
    print('Hierarchical Student-t extension run complete.')
    print(summary)


if __name__ == '__main__':
    main()
