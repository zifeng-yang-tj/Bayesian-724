from __future__ import annotations

import numpy as np
import pandas as pd


def posterior_membership_probabilities(z_samples: np.ndarray, k: int) -> np.ndarray:
    probs = np.zeros((z_samples.shape[1], k), dtype=float)
    for cluster in range(k):
        probs[:, cluster] = (z_samples == cluster).mean(axis=0)
    return probs


def hard_assign(probabilities: np.ndarray) -> np.ndarray:
    return probabilities.argmax(axis=1)


def posterior_predictive_mean(beta_samples: np.ndarray, z_samples: np.ndarray, X: np.ndarray) -> np.ndarray:
    draws, n = z_samples.shape[0], z_samples.shape[1]
    predictions = np.zeros((draws, n), dtype=float)
    for s in range(draws):
        beta = beta_samples[s]
        labels = z_samples[s]
        predictions[s] = np.sum(X * beta[labels], axis=1)
    return predictions.mean(axis=0)


def regression_error(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    return {
        'rmse': float(np.sqrt(np.mean(residual**2))),
        'mae': float(np.mean(np.abs(residual))),
    }


def subgroup_feature_summary(
    assignments: np.ndarray,
    df: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    rows = []
    for cluster in sorted(np.unique(assignments)):
        cluster_df = df.loc[assignments == cluster, feature_names]
        for feature in feature_names:
            rows.append(
                {
                    'cluster': int(cluster),
                    'feature': feature,
                    'mean': float(cluster_df[feature].mean()),
                    'std': float(cluster_df[feature].std(ddof=1)) if len(cluster_df) > 1 else 0.0,
                    'median': float(cluster_df[feature].median()),
                    'n': int(len(cluster_df)),
                }
            )
    return pd.DataFrame(rows)


def cluster_response_summary(assignments: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for cluster in sorted(np.unique(assignments)):
        values = y[assignments == cluster]
        rows.append(
            {
                'cluster': int(cluster),
                'mean_response': float(values.mean()),
                'std_response': float(values.std(ddof=1)) if values.size > 1 else 0.0,
                'median_response': float(np.median(values)),
                'n': int(values.size),
            }
        )
    return pd.DataFrame(rows)
