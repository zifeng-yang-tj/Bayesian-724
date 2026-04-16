from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def build_model_comparison_table(summary_dir: str | Path = 'outputs/tables') -> pd.DataFrame:
    summary_dir = Path(summary_dir)
    rows = []
    for path in sorted(summary_dir.glob('*_summary.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        if 'model_name' not in payload:
            continue
        rows.append(
            {
                'model_name': payload.get('model_name'),
                'k': payload.get('k'),
                'n_draws': payload.get('n_draws'),
                'mean_log_likelihood': payload.get('mean_log_likelihood'),
                'rmse': payload.get('predictive_error', {}).get('rmse'),
                'mae': payload.get('predictive_error', {}).get('mae'),
                'cluster_size_mean': payload.get('cluster_size_mean'),
                'high_risk_cluster_by_mean_response': payload.get('high_risk_cluster_by_mean_response'),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(['k', 'model_name']).reset_index(drop=True)
