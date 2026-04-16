from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLINICALLY_IMPORTANT_FEATURES, load_diabetes_data, summarize_diabetes_data
from .diagnostics import summarize_chain
from .evaluation import (
    cluster_response_summary,
    hard_assign,
    posterior_membership_probabilities,
    posterior_predictive_mean,
    regression_error,
    subgroup_feature_summary,
)
from .plots import (
    plot_cluster_probabilities,
    plot_coefficient_profiles,
    plot_correlation_heatmap,
    plot_diagnostics_panel,
    plot_key_feature_scatter,
    plot_response_histogram,
    plot_running_mean,
    plot_trace,
)
from .preprocess import prepare_diabetes_data, save_prepared_data
from .utils import ensure_dir, save_json, save_npz


OUTPUTS = Path('outputs')
FIGURES = OUTPUTS / 'figures'
TABLES = OUTPUTS / 'tables'
CHAINS = OUTPUTS / 'chains'


def setup_output_dirs() -> None:
    for path in [OUTPUTS, FIGURES, TABLES, CHAINS, Path('report_assets')]:
        ensure_dir(path)


def load_and_prepare(drop_duplicates: bool = False, restandardize: bool = False):
    dataset = load_diabetes_data()
    prepared = prepare_diabetes_data(dataset, drop_duplicates=drop_duplicates, restandardize=restandardize)
    return dataset, prepared


def run_preprocessing_outputs(drop_duplicates: bool = False, restandardize: bool = False) -> dict[str, object]:
    setup_output_dirs()
    dataset, prepared = load_and_prepare(drop_duplicates=drop_duplicates, restandardize=restandardize)
    summary = summarize_diabetes_data(dataset)
    summary['drop_duplicates'] = drop_duplicates
    summary['removed_duplicates'] = prepared.removed_duplicates
    summary['restandardized_for_modeling'] = prepared.restandardized_for_modeling
    save_json(summary, TABLES / 'data_summary.json')
    prepared.processed_df.describe().to_csv(TABLES / 'processed_descriptive_stats.csv')
    save_prepared_data(prepared, str(TABLES / 'prepared_diabetes_data'))
    plot_response_histogram(prepared.y, FIGURES / 'response_histogram.png')
    plot_correlation_heatmap(prepared.raw_df, prepared.feature_columns, FIGURES / 'predictor_correlation_heatmap.png')
    for feature in CLINICALLY_IMPORTANT_FEATURES:
        plot_key_feature_scatter(
            prepared.raw_df,
            x_feature=feature,
            y_feature='target',
            output_path=FIGURES / f'{feature}_vs_target.png',
            title=f'Diabetes response vs {feature}',
        )
    return summary


def summarize_model_results(results, prepared, model_name: str, k: int, feature_names: list[str]) -> dict[str, object]:
    setup_output_dirs()
    probs = posterior_membership_probabilities(results.z_samples, k)
    assignments = hard_assign(probs)
    y_pred = posterior_predictive_mean(results.beta_samples, results.z_samples, prepared.X)
    errors = regression_error(prepared.y, y_pred)

    beta_mean = results.beta_samples.mean(axis=0)
    beta_q025 = np.quantile(results.beta_samples, 0.025, axis=0)
    beta_q975 = np.quantile(results.beta_samples, 0.975, axis=0)
    rows = []
    for cluster in range(k):
        for j, feature in enumerate(feature_names):
            rows.append(
                {
                    'cluster': cluster,
                    'feature': feature,
                    'mean': beta_mean[cluster, j],
                    'q025': beta_q025[cluster, j],
                    'q975': beta_q975[cluster, j],
                }
            )
    pd.DataFrame(rows).to_csv(TABLES / f'{model_name}_k{k}_beta_summary.csv', index=False)
    pd.DataFrame(probs, columns=[f'cluster_{i}' for i in range(k)]).to_csv(
        TABLES / f'{model_name}_k{k}_membership_probabilities.csv', index=False
    )

    key_feature_summary = subgroup_feature_summary(assignments, prepared.raw_df, CLINICALLY_IMPORTANT_FEATURES)
    key_feature_summary.to_csv(TABLES / f'{model_name}_k{k}_key_feature_profile.csv', index=False)
    response_summary = cluster_response_summary(assignments, prepared.y)
    response_summary.to_csv(TABLES / f'{model_name}_k{k}_response_by_cluster.csv', index=False)

    save_npz(
        CHAINS / f'{model_name}_k{k}_posterior_samples.npz',
        beta_samples=results.beta_samples,
        sigma2_samples=results.sigma2_samples,
        pi_samples=results.pi_samples,
        z_samples=results.z_samples,
        cluster_sizes=results.cluster_sizes,
        log_likelihood=results.log_likelihood,
    )

    plot_cluster_probabilities(
        probs,
        FIGURES / f'{model_name}_k{k}_membership_heatmap.png',
        title=f'{model_name} membership probabilities (K={k})',
    )
    plot_trace(
        results.log_likelihood,
        FIGURES / f'{model_name}_k{k}_loglik_trace.png',
        title=f'{model_name} log-likelihood trace (K={k})',
    )
    plot_running_mean(
        results.log_likelihood,
        FIGURES / f'{model_name}_k{k}_loglik_running_mean.png',
        title=f'{model_name} log-likelihood running mean (K={k})',
    )
    plot_trace(
        results.pi_samples[:, 0],
        FIGURES / f'{model_name}_k{k}_pi1_trace.png',
        title=f'{model_name} first mixture weight trace (K={k})',
    )
    plot_coefficient_profiles(
        beta_mean,
        feature_names,
        FIGURES / f'{model_name}_k{k}_coefficient_profiles.png',
        title=f'{model_name} coefficient profiles (K={k})',
    )


    diagnostics = [
        (results.log_likelihood, 'log-likelihood'),
        (results.pi_samples[:, 0], 'mixture weight pi_1'),
        (results.cluster_sizes[:, 0], 'cluster 0 size'),
        (results.beta_samples[:, 0, 0], 'cluster 0 intercept'),
    ]
    if k > 1:
        diagnostics.append((results.beta_samples[:, 1, 0], 'cluster 1 intercept'))
    if results.sigma2_samples.ndim == 2:
        diagnostics.append((results.sigma2_samples[:, 0], 'cluster 0 sigma^2'))
    if results.beta_samples.shape[2] > 3:
        diagnostics.append((results.beta_samples[:, 0, 3], 'cluster 0 beta_bmi'))
    if hasattr(results, 'nu_samples'):
        diagnostics.append((results.nu_samples, 'Student-t nu'))

    plot_diagnostics_panel(
        diagnostics,
        FIGURES / f'{model_name}_k{k}_diagnostics_panel.png',
        title=f'{model_name} diagnostics panel (K={k})',
    )

    cluster_size_mean = results.cluster_sizes.mean(axis=0)
    high_risk_row = response_summary.loc[response_summary['mean_response'].idxmax()]
    high_risk_cluster = int(high_risk_row['cluster'])
    summary = {
        'model_name': model_name,
        'k': k,
        'n_draws': int(results.z_samples.shape[0]),
        'ordering_reference': results.ordering_reference,
        'mean_log_likelihood': float(results.log_likelihood.mean()),
        'cluster_size_mean': cluster_size_mean.tolist(),
        'predictive_error': errors,
        'pi_0_summary': summarize_chain(results.pi_samples[:, 0]),
        'response_by_cluster': response_summary.to_dict(orient='records'),
        'clinically_important_features_used': CLINICALLY_IMPORTANT_FEATURES,
        'key_feature_profile_file': f'{model_name}_k{k}_key_feature_profile.csv',
        'high_risk_cluster_by_mean_response': high_risk_cluster,
    }
    save_json(summary, TABLES / f'{model_name}_k{k}_summary.json')
    return summary
