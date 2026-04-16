from __future__ import annotations

import numpy as np

from .utils import effective_sample_size


def autocorrelation(x: np.ndarray, max_lag: int = 40) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    x = x - x.mean()
    var = np.dot(x, x)
    if var == 0:
        return np.zeros(max_lag + 1)
    acf = [1.0]
    for lag in range(1, max_lag + 1):
        acf.append(float(np.dot(x[:-lag], x[lag:]) / var))
    return np.array(acf)


def summarize_chain(samples: np.ndarray) -> dict[str, float]:
    x = np.asarray(samples, dtype=float).reshape(-1)
    return {
        'mean': float(x.mean()),
        'std': float(x.std(ddof=1)),
        'q025': float(np.quantile(x, 0.025)),
        'median': float(np.quantile(x, 0.5)),
        'q975': float(np.quantile(x, 0.975)),
        'ess': float(effective_sample_size(x)),
    }
