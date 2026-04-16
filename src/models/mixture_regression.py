from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator, default_rng
from scipy.special import logsumexp
from sklearn.cluster import KMeans


@dataclass
class MixturePrior:
    alpha_dirichlet: float = 1.0
    beta_prior_var: float = 25.0
    sigma_a0: float = 2.0
    sigma_b0: float = 2.0


@dataclass
class MixtureRegressionResults:
    beta_samples: np.ndarray
    sigma2_samples: np.ndarray
    pi_samples: np.ndarray
    z_samples: np.ndarray
    cluster_sizes: np.ndarray
    log_likelihood: np.ndarray
    ordering_reference: str


class BayesianMixtureRegression:
    def __init__(
        self,
        n_clusters: int,
        prior: MixturePrior | None = None,
        random_state: int = 123,
        init_method: str = 'kmeans',
        min_cluster_size: int = 10,
    ) -> None:
        self.n_clusters = n_clusters
        self.prior = prior or MixturePrior()
        self.random_state = random_state
        self.init_method = init_method
        self.min_cluster_size = min_cluster_size

    def _repair_small_clusters(
        self,
        z: np.ndarray,
        rng: Generator,
        probs: np.ndarray | None = None,
    ) -> np.ndarray:
        counts = np.bincount(z, minlength=self.n_clusters)
        while counts.min() < self.min_cluster_size:
            target = int(np.argmin(counts))
            source = int(np.argmax(counts))
            if source == target or counts[source] <= self.min_cluster_size:
                break
            source_idx = np.where(z == source)[0]
            n_to_move = min(self.min_cluster_size - counts[target], counts[source] - self.min_cluster_size)
            if n_to_move <= 0:
                break
            if probs is not None:
                ranked = source_idx[np.argsort(probs[source_idx, target])[::-1]]
                chosen = ranked[:n_to_move]
            else:
                chosen = rng.choice(source_idx, size=n_to_move, replace=False)
            z = z.copy()
            z[chosen] = target
            counts = np.bincount(z, minlength=self.n_clusters)
        return z

    def _initialize(self, X: np.ndarray, y: np.ndarray, rng: Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _, p = X.shape
        if self.init_method == 'kmeans':
            km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
            z = km.fit_predict(X[:, 1:])
        else:
            z = rng.integers(0, self.n_clusters, size=X.shape[0])
        z = self._repair_small_clusters(z, rng)
        beta = np.zeros((self.n_clusters, p), dtype=float)
        sigma2 = np.ones(self.n_clusters, dtype=float)
        pi = np.full(self.n_clusters, 1.0 / self.n_clusters, dtype=float)
        ridge = 1e-6 * np.eye(p)
        for k in range(self.n_clusters):
            idx = np.where(z == k)[0]
            if idx.size <= p:
                beta[k] = rng.normal(0.0, 0.5, size=p)
                sigma2[k] = 1.0
                continue
            XtX = X[idx].T @ X[idx] + ridge
            Xty = X[idx].T @ y[idx]
            beta[k] = np.linalg.solve(XtX, Xty)
            resid = y[idx] - X[idx] @ beta[k]
            sigma2[k] = max(np.var(resid), 0.5)
        return z, beta, sigma2, pi

    def _sample_z(
        self,
        X: np.ndarray,
        y: np.ndarray,
        beta: np.ndarray,
        sigma2: np.ndarray,
        pi: np.ndarray,
        rng: Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        log_probs = np.zeros((n, self.n_clusters), dtype=float)
        for k in range(self.n_clusters):
            mean_k = X @ beta[k]
            log_probs[:, k] = (
                np.log(pi[k] + 1e-12)
                - 0.5 * np.log(2.0 * np.pi * sigma2[k])
                - 0.5 * ((y - mean_k) ** 2) / sigma2[k]
            )
        log_probs -= logsumexp(log_probs, axis=1, keepdims=True)
        probs = np.exp(log_probs)
        uniforms = rng.random(n)
        cumulative = np.cumsum(probs, axis=1)
        z = (uniforms[:, None] > cumulative).sum(axis=1)
        z = self._repair_small_clusters(z, rng, probs=probs)
        return z, probs

    def _sample_pi(self, z: np.ndarray, rng: Generator) -> np.ndarray:
        counts = np.bincount(z, minlength=self.n_clusters)
        alpha = np.full(self.n_clusters, self.prior.alpha_dirichlet) + counts
        return rng.dirichlet(alpha)

    def _sample_beta_sigma2(self, X: np.ndarray, y: np.ndarray, z: np.ndarray, rng: Generator) -> tuple[np.ndarray, np.ndarray]:
        _, p = X.shape
        beta = np.zeros((self.n_clusters, p), dtype=float)
        sigma2 = np.zeros(self.n_clusters, dtype=float)
        V0_inv = np.eye(p) / self.prior.beta_prior_var
        m0 = np.zeros(p, dtype=float)
        for k in range(self.n_clusters):
            idx = np.where(z == k)[0]
            nk = idx.size
            if nk == 0:
                beta[k] = rng.multivariate_normal(np.zeros(p), self.prior.beta_prior_var * np.eye(p))
                sigma2[k] = 1.0 / rng.gamma(shape=self.prior.sigma_a0, scale=1.0 / self.prior.sigma_b0)
                continue
            Xk = X[idx]
            yk = y[idx]
            beta_ols = np.linalg.lstsq(Xk, yk, rcond=None)[0]
            resid = yk - Xk @ beta_ols
            shape = self.prior.sigma_a0 + nk / 2.0
            scale = self.prior.sigma_b0 + 0.5 * np.dot(resid, resid)
            sigma2_k = 1.0 / rng.gamma(shape=shape, scale=1.0 / scale)
            Vk_inv = V0_inv + (Xk.T @ Xk) / sigma2_k
            Vk = np.linalg.inv(Vk_inv)
            mk = Vk @ (V0_inv @ m0 + (Xk.T @ yk) / sigma2_k)
            beta[k] = rng.multivariate_normal(mk, Vk)
            resid_post = yk - Xk @ beta[k]
            scale_post = self.prior.sigma_b0 + 0.5 * np.dot(resid_post, resid_post)
            sigma2[k] = 1.0 / rng.gamma(shape=shape, scale=1.0 / scale_post)
        return beta, sigma2

    def _order_components(self, beta: np.ndarray, sigma2: np.ndarray, pi: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(beta[:, 0])
        relabel = np.zeros_like(order)
        relabel[order] = np.arange(self.n_clusters)
        return beta[order], sigma2[order], pi[order], relabel[z]

    def _log_likelihood(self, X: np.ndarray, y: np.ndarray, beta: np.ndarray, sigma2: np.ndarray, pi: np.ndarray) -> float:
        n = X.shape[0]
        log_probs = np.zeros((n, self.n_clusters), dtype=float)
        for k in range(self.n_clusters):
            mean_k = X @ beta[k]
            log_probs[:, k] = (
                np.log(pi[k] + 1e-12)
                - 0.5 * np.log(2.0 * np.pi * sigma2[k])
                - 0.5 * ((y - mean_k) ** 2) / sigma2[k]
            )
        return float(logsumexp(log_probs, axis=1).sum())

    def fit(self, X: np.ndarray, y: np.ndarray, n_iter: int = 3000, burn_in: int = 1000, thin: int = 1) -> MixtureRegressionResults:
        rng = default_rng(self.random_state)
        z, beta, sigma2, pi = self._initialize(X, y, rng)
        kept = (n_iter - burn_in) // thin
        if kept <= 0:
            raise ValueError('n_iter must be greater than burn_in and compatible with thin.')
        beta_samples = np.zeros((kept, self.n_clusters, X.shape[1]), dtype=float)
        sigma2_samples = np.zeros((kept, self.n_clusters), dtype=float)
        pi_samples = np.zeros((kept, self.n_clusters), dtype=float)
        z_samples = np.zeros((kept, X.shape[0]), dtype=int)
        cluster_sizes = np.zeros((kept, self.n_clusters), dtype=int)
        log_likelihood = np.zeros(kept, dtype=float)
        save_idx = 0
        for it in range(n_iter):
            z, _ = self._sample_z(X, y, beta, sigma2, pi, rng)
            pi = self._sample_pi(z, rng)
            beta, sigma2 = self._sample_beta_sigma2(X, y, z, rng)
            beta, sigma2, pi, z = self._order_components(beta, sigma2, pi, z)
            if it >= burn_in and (it - burn_in) % thin == 0:
                beta_samples[save_idx] = beta
                sigma2_samples[save_idx] = sigma2
                pi_samples[save_idx] = pi
                z_samples[save_idx] = z
                cluster_sizes[save_idx] = np.bincount(z, minlength=self.n_clusters)
                log_likelihood[save_idx] = self._log_likelihood(X, y, beta, sigma2, pi)
                save_idx += 1
        return MixtureRegressionResults(
            beta_samples=beta_samples,
            sigma2_samples=sigma2_samples,
            pi_samples=pi_samples,
            z_samples=z_samples,
            cluster_sizes=cluster_sizes,
            log_likelihood=log_likelihood,
            ordering_reference='cluster intercept',
        )
