from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .utils import ensure_dir, running_mean


def set_plot_style() -> None:
    sns.set_theme(style='whitegrid', context='talk')


def plot_response_histogram(y: np.ndarray, output_path: str | Path, title: str = 'Diabetes Progression Response Distribution') -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(8, 5))
    plt.hist(y, bins=20, color='#8c564b', edgecolor='black')
    plt.xlabel('Response')
    plt.ylabel('Count')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_correlation_heatmap(df, columns: list[str], output_path: str | Path) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    corr = df[columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', center=0)
    plt.title('Predictor Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_trace(samples: np.ndarray, output_path: str | Path, title: str) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(9, 4))
    plt.plot(samples, linewidth=0.8)
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_running_mean(samples: np.ndarray, output_path: str | Path, title: str) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(9, 4))
    plt.plot(running_mean(np.asarray(samples, dtype=float).reshape(-1)), linewidth=1.0)
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Running mean')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_cluster_probabilities(probabilities: np.ndarray, output_path: str | Path, title: str) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(10, 5))
    sns.heatmap(probabilities, cmap='viridis')
    plt.title(title)
    plt.xlabel('Cluster')
    plt.ylabel('Observation')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_key_feature_scatter(df, x_feature: str, y_feature: str, output_path: str | Path, title: str | None = None) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x=x_feature, y=y_feature, s=40, alpha=0.8)
    plt.title(title or f'{y_feature} vs {x_feature}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_coefficient_profiles(beta_mean: np.ndarray, feature_names: list[str], output_path: str | Path, title: str) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(11, 5))
    x = np.arange(len(feature_names))
    for cluster in range(beta_mean.shape[0]):
        plt.plot(x, beta_mean[cluster], marker='o', linewidth=2, label=f'cluster {cluster}')
    plt.xticks(x, feature_names, rotation=45, ha='right')
    plt.ylabel('Posterior mean coefficient')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()



def plot_diagnostics_panel(
    diagnostics: list[tuple[np.ndarray, str]],
    output_path: str | Path,
    title: str,
) -> None:
    set_plot_style()
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    n_panels = len(diagnostics)
    n_cols = 2
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.6 * n_rows), squeeze=False)
    axes_flat = axes.ravel()
    for ax, (series, label) in zip(axes_flat, diagnostics):
        ax.plot(np.asarray(series, dtype=float).reshape(-1), linewidth=0.9)
        ax.set_title(label)
        ax.set_xlabel('Saved draw')
        ax.set_ylabel('Value')
    for ax in axes_flat[n_panels:]:
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
