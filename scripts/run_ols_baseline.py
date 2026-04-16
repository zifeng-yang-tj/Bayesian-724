from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.project_pipeline import load_and_prepare, setup_output_dirs, FIGURES, TABLES
from src.evaluation import regression_error
from src.plots import plot_coefficient_profiles
from src.utils import save_json


def main() -> None:
    setup_output_dirs()
    _, prepared = load_and_prepare(drop_duplicates=False, restandardize=False)
    X = prepared.X
    y = prepared.y

    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ beta_hat
    errors = regression_error(y, y_pred)
    resid = y - y_pred
    sigma2_hat = float(np.var(resid, ddof=X.shape[1]))

    beta_df = pd.DataFrame(
        {
            'feature': prepared.intercept_feature_columns,
            'estimate': beta_hat,
        }
    )
    beta_df.to_csv(TABLES / 'ols_baseline_beta_summary.csv', index=False)

    plot_coefficient_profiles(
        beta_hat[None, :],
        prepared.intercept_feature_columns,
        FIGURES / 'ols_baseline_coefficient_profiles.png',
        title='OLS baseline coefficient profile',
    )

    summary = {
        'model_name': 'ols_baseline',
        'predictive_error': errors,
        'sigma2_hat': sigma2_hat,
        'response_mean': float(y.mean()),
        'response_std': float(y.std(ddof=1)),
        'n': int(len(y)),
    }
    save_json(summary, TABLES / 'ols_baseline_summary.json')
    print(summary)


if __name__ == '__main__':
    main()
