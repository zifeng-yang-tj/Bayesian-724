from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_diabetes


@dataclass
class DiabetesDataset:
    df: pd.DataFrame
    feature_columns: list[str]
    response_column: str
    source_name: str


CLINICALLY_IMPORTANT_FEATURES = ['bmi', 'bp', 's5']


def load_diabetes_data() -> DiabetesDataset:
    diabetes = load_diabetes(as_frame=True)
    df = diabetes.frame.copy()
    feature_columns = [col for col in df.columns if col != 'target']
    return DiabetesDataset(
        df=df,
        feature_columns=feature_columns,
        response_column='target',
        source_name='sklearn.datasets.load_diabetes(as_frame=True)',
    )


def summarize_diabetes_data(dataset: DiabetesDataset) -> dict[str, object]:
    df = dataset.df
    summary = {
        'data_source': dataset.source_name,
        'n_rows': int(df.shape[0]),
        'n_columns': int(df.shape[1]),
        'feature_count': len(dataset.feature_columns),
        'missing_values': int(df.isna().sum().sum()),
        'duplicates_total': int(df.duplicated().sum()),
        'response_mean': float(df[dataset.response_column].mean()),
        'response_std': float(df[dataset.response_column].std(ddof=1)),
        'predictors_already_standardized_in_source': True,
        'clinically_important_features': CLINICALLY_IMPORTANT_FEATURES,
    }
    return summary
