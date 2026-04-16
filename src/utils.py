from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_npz(path: str | Path, **arrays: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(path, **arrays)


def running_mean(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.cumsum(values) / np.arange(1, values.size + 1)


def effective_sample_size(samples: np.ndarray, max_lag: int | None = None) -> float:
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1:
        x = x.reshape(-1)
    n = x.size
    if n < 4:
        return float(n)
    x = x - x.mean()
    variance = np.dot(x, x) / n
    if variance <= 0:
        return float(n)
    if max_lag is None:
        max_lag = min(n // 2, 200)
    autocorr_sum = 0.0
    for lag in range(1, max_lag + 1):
        cov = np.dot(x[:-lag], x[lag:]) / (n - lag)
        rho = cov / variance
        if rho <= 0:
            break
        autocorr_sum += rho
    return float(n / (1.0 + 2.0 * autocorr_sum))
