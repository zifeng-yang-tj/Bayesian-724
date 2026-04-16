from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import DiabetesDataset


@dataclass
class PreparedData:
    X: np.ndarray
    y: np.ndarray
    feature_columns: list[str]
    intercept_feature_columns: list[str]
    feature_means_used: np.ndarray
    feature_stds_used: np.ndarray
    raw_df: pd.DataFrame
    processed_df: pd.DataFrame
    removed_duplicates: int
    source_already_standardized: bool
    restandardized_for_modeling: bool


def prepare_diabetes_data(
    dataset: DiabetesDataset,
    drop_duplicates: bool = False,
    restandardize: bool = False,
) -> PreparedData:
    df = dataset.df.copy()
    removed_duplicates = 0
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed_duplicates = before - len(df)

    X_base = df[dataset.feature_columns].to_numpy(dtype=float)
    means = X_base.mean(axis=0)
    stds = X_base.std(axis=0, ddof=1)
    stds = np.where(stds == 0, 1.0, stds)

    if restandardize:
        X_model = (X_base - means) / stds
    else:
        X_model = X_base.copy()

    X = np.column_stack([np.ones(X_model.shape[0]), X_model])
    processed_df = df.copy()
    for idx, col in enumerate(dataset.feature_columns):
        processed_df[f'{col}_used_in_model'] = X_model[:, idx]

    return PreparedData(
        X=X,
        y=df[dataset.response_column].to_numpy(dtype=float),
        feature_columns=dataset.feature_columns,
        intercept_feature_columns=['intercept', *dataset.feature_columns],
        feature_means_used=means,
        feature_stds_used=stds,
        raw_df=dataset.df.copy(),
        processed_df=processed_df,
        removed_duplicates=removed_duplicates,
        source_already_standardized=True,
        restandardized_for_modeling=restandardize,
    )


def save_prepared_data(prepared: PreparedData, output_prefix: str) -> None:
    np.savez_compressed(
        f'{output_prefix}.npz',
        X=prepared.X,
        y=prepared.y,
        feature_means_used=prepared.feature_means_used,
        feature_stds_used=prepared.feature_stds_used,
    )
    prepared.processed_df.to_csv(f'{output_prefix}.csv', index=False)
