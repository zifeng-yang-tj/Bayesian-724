from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.models.hierarchical_mixture import HierarchicalBayesianMixtureRegression, HierarchicalPrior
from src.project_pipeline import load_and_prepare, summarize_model_results, setup_output_dirs, TABLES
from src.utils import save_json, save_npz


CONFIGS = {
    'baseline': HierarchicalPrior(),
    'stronger_shrinkage': HierarchicalPrior(mu_prior_var=10.0, tau_a0=2.0, tau_b0=1.0),
    'weaker_shrinkage': HierarchicalPrior(mu_prior_var=100.0, tau_a0=2.0, tau_b0=5.0),
}


def main() -> None:
    setup_output_dirs()
    _, prepared = load_and_prepare(drop_duplicates=False, restandardize=False)
    rows = []
    full_summary = {}
    for idx, (name, prior) in enumerate(CONFIGS.items()):
        model = HierarchicalBayesianMixtureRegression(
            n_clusters=2,
            prior=prior,
            random_state=123 + idx,
            init_method='kmeans',
        )
        results = model.fit(prepared.X, prepared.y, n_iter=5000, burn_in=2000, thin=1)
        model_name = f'model_b_{name}'
        summary = summarize_model_results(results, prepared, model_name, 2, prepared.intercept_feature_columns)
        summary['prior_hyperparameters'] = {
            'alpha_dirichlet': prior.alpha_dirichlet,
            'sigma_a0': prior.sigma_a0,
            'sigma_b0': prior.sigma_b0,
            'mu_prior_var': prior.mu_prior_var,
            'tau_a0': prior.tau_a0,
            'tau_b0': prior.tau_b0,
        }
        save_json(summary, TABLES / f'{model_name}_summary.json')
        save_npz(
            ROOT / 'outputs' / 'chains' / f'{model_name}_hierarchical_latents.npz',
            mu_samples=results.mu_samples,
            tau2_samples=results.tau2_samples,
        )
        rows.append(
            {
                'config': name,
                'mean_log_likelihood': summary['mean_log_likelihood'],
                'rmse': summary['predictive_error']['rmse'],
                'mae': summary['predictive_error']['mae'],
                'cluster_size_mean': summary['cluster_size_mean'],
                'high_risk_cluster_by_mean_response': summary['high_risk_cluster_by_mean_response'],
                'mu_prior_var': prior.mu_prior_var,
                'tau_a0': prior.tau_a0,
                'tau_b0': prior.tau_b0,
            }
        )
        full_summary[name] = summary
    pd.DataFrame(rows).to_csv(TABLES / 'model_b_prior_sensitivity_summary.csv', index=False)
    save_json(full_summary, TABLES / 'model_b_prior_sensitivity_full.json')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
