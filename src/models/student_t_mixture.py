from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator, default_rng
from scipy.special import gammaln, logsumexp
from sklearn.cluster import KMeans


@dataclass
class StudentTPrior:
    alpha_dirichlet: float = 1.0
    sigma_a0: float = 2.0
    sigma_b0: float = 2.0
    mu_prior_var: float = 25.0
    tau_a0: float = 2.0
    tau_b0: float = 2.0
    nu_prior_rate: float = 0.1
    nu_init: float = 8.0
    nu_proposal_scale: float = 0.15


@dataclass
class StudentTMixtureResults:
    beta_samples: np.ndarray
    sigma2_samples: np.ndarray
    pi_samples: np.ndarray
    z_samples: np.ndarray
    mu_samples: np.ndarray
    tau2_samples: np.ndarray
    cluster_sizes: np.ndarray
    log_likelihood: np.ndarray
    nu_samples: np.ndarray
    nu_acceptance_rate: float
    ordering_reference: str


class BayesianStudentTMixtureRegression:
    def __init__(
        self,
        n_clusters: int,
        prior: StudentTPrior | None = None,
        random_state: int = 123,
        init_method: str = 'kmeans',
        min_cluster_size: int = 10,
    ) -> None:
        self.n_clusters = n_clusters
        self.prior = prior or StudentTPrior()
        self.random_state = random_state
        self.init_method = init_method
        self.min_cluster_size = min_cluster_size

    def _repair_small_clusters(self, z: np.ndarray, rng: Generator, probs: np.ndarray | None = None) -> np.ndarray:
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

    def _initialize(self, X: np.ndarray, y: np.ndarray, rng: Generator):
        _, p = X.shape
        if self.init_method == 'kmeans':
            km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
            z = km.fit_predict(X[:, 1:])
        else:
            z = rng.integers(0, self.n_clusters, size=X.shape[0])
        z = self._repair_small_clusters(z, rng)
        beta = np.zeros((self.n_clusters, p), dtype=float)
        sigma2 = np.ones(self.n_clusters, dtype=float)
        for k in range(self.n_clusters):
            idx = np.where(z == k)[0]
            if idx.size > p:
                beta[k] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
                resid = y[idx] - X[idx] @ beta[k]
                sigma2[k] = max(np.var(resid), 1.0)
            else:
                beta[k] = rng.normal(0.0, 0.2, size=p)
                sigma2[k] = 1.0
        pi = np.full(self.n_clusters, 1.0 / self.n_clusters)
        mu = beta.mean(axis=0)
        tau2 = np.var(beta, axis=0) + 1.0
        lambdas = np.ones(X.shape[0], dtype=float)
        nu = self.prior.nu_init
        return z, beta, sigma2, pi, mu, tau2, lambdas, nu

    def _student_t_logpdf(self, y: np.ndarray, mean: np.ndarray, sigma2: float, nu: float) -> np.ndarray:
        resid2 = ((y - mean) ** 2) / sigma2
        return (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * np.log(nu * np.pi * sigma2)
            - ((nu + 1.0) / 2.0) * np.log1p(resid2 / nu)
        )

    def _sample_z(self, X, y, beta, sigma2, pi, nu, rng):
        n = X.shape[0]
        log_probs = np.zeros((n, self.n_clusters), dtype=float)
        for k in range(self.n_clusters):
            mean_k = X @ beta[k]
            log_probs[:, k] = np.log(pi[k] + 1e-12) + self._student_t_logpdf(y, mean_k, sigma2[k], nu)
        log_probs -= logsumexp(log_probs, axis=1, keepdims=True)
        probs = np.exp(log_probs)
        uniforms = rng.random(n)
        cumulative = np.cumsum(probs, axis=1)
        z = (uniforms[:, None] > cumulative).sum(axis=1)
        z = self._repair_small_clusters(z, rng, probs=probs)
        return z, probs

    def _sample_pi(self, z, rng):
        counts = np.bincount(z, minlength=self.n_clusters)
        alpha = np.full(self.n_clusters, self.prior.alpha_dirichlet) + counts
        return rng.dirichlet(alpha)

    def _sample_lambdas(self, X, y, z, beta, sigma2, nu, rng):
        lambdas = np.ones(X.shape[0], dtype=float)
        for k in range(self.n_clusters):
            idx = np.where(z == k)[0]
            if idx.size == 0:
                continue
            resid2 = ((y[idx] - X[idx] @ beta[k]) ** 2) / sigma2[k]
            shape = (nu + 1.0) / 2.0
            rate = (nu + resid2) / 2.0
            lambdas[idx] = rng.gamma(shape=shape, scale=1.0 / rate)
        return lambdas

    def _sample_beta_sigma2(self, X, y, z, lambdas, mu, tau2, rng):
        _, p = X.shape
        beta = np.zeros((self.n_clusters, p), dtype=float)
        sigma2 = np.zeros(self.n_clusters, dtype=float)
        Sigma_inv = np.diag(1.0 / tau2)
        for k in range(self.n_clusters):
            idx = np.where(z == k)[0]
            nk = idx.size
            if nk == 0:
                beta[k] = rng.multivariate_normal(mu, np.diag(tau2))
                sigma2[k] = 1.0 / rng.gamma(shape=self.prior.sigma_a0, scale=1.0 / self.prior.sigma_b0)
                continue
            Xk = X[idx]
            yk = y[idx]
            lam = lambdas[idx]
            WX = Xk * lam[:, None]
            beta_wls = np.linalg.lstsq(np.sqrt(lam)[:, None] * Xk, np.sqrt(lam) * yk, rcond=None)[0]
            resid = yk - Xk @ beta_wls
            shape = self.prior.sigma_a0 + nk / 2.0
            scale = self.prior.sigma_b0 + 0.5 * np.sum(lam * resid**2)
            sigma2_k = 1.0 / rng.gamma(shape=shape, scale=1.0 / scale)
            Vk_inv = Sigma_inv + (Xk.T @ WX) / sigma2_k
            Vk = np.linalg.inv(Vk_inv)
            mk = Vk @ (Sigma_inv @ mu + (Xk.T @ (lam * yk)) / sigma2_k)
            beta[k] = rng.multivariate_normal(mk, Vk)
            resid_post = yk - Xk @ beta[k]
            scale_post = self.prior.sigma_b0 + 0.5 * np.sum(lam * resid_post**2)
            sigma2[k] = 1.0 / rng.gamma(shape=shape, scale=1.0 / scale_post)
        return beta, sigma2

    def _sample_mu(self, beta, tau2, rng):
        p = beta.shape[1]
        V0_inv = np.eye(p) / self.prior.mu_prior_var
        Sigma_inv = np.diag(1.0 / tau2)
        Vn = np.linalg.inv(V0_inv + self.n_clusters * Sigma_inv)
        mn = Vn @ (Sigma_inv @ beta.sum(axis=0))
        return rng.multivariate_normal(mn, Vn)

    def _sample_tau2(self, beta, mu, rng):
        tau2 = np.zeros(beta.shape[1], dtype=float)
        for j in range(beta.shape[1]):
            shape = self.prior.tau_a0 + self.n_clusters / 2.0
            scale = self.prior.tau_b0 + 0.5 * np.sum((beta[:, j] - mu[j]) ** 2)
            tau2[j] = 1.0 / rng.gamma(shape=shape, scale=1.0 / scale)
        return tau2

    def _log_nu_posterior(self, nu: float, lambdas: np.ndarray) -> float:
        if nu <= 2.0:
            return -np.inf
        half_nu = nu / 2.0
        n = lambdas.size
        log_prior = np.log(self.prior.nu_prior_rate) - self.prior.nu_prior_rate * (nu - 2.0)
        return float(
            n * (half_nu * np.log(half_nu) - gammaln(half_nu))
            + (half_nu - 1.0) * np.log(lambdas).sum()
            - half_nu * lambdas.sum()
            + log_prior
        )

    def _sample_nu(self, nu: float, lambdas: np.ndarray, rng: Generator) -> tuple[float, float]:
        eta_current = np.log(nu - 2.0)
        eta_prop = eta_current + rng.normal(0.0, self.prior.nu_proposal_scale)
        nu_prop = 2.0 + np.exp(eta_prop)
        logp_current = self._log_nu_posterior(nu, lambdas) + eta_current
        logp_prop = self._log_nu_posterior(nu_prop, lambdas) + eta_prop
        log_alpha = logp_prop - logp_current
        if np.log(rng.random()) < min(0.0, log_alpha):
            return nu_prop, 1.0
        return nu, 0.0

    def _order_components(self, beta, sigma2, pi, z):
        order = np.argsort(beta[:, 0])
        relabel = np.zeros_like(order)
        relabel[order] = np.arange(self.n_clusters)
        return beta[order], sigma2[order], pi[order], relabel[z]

    def _log_likelihood(self, X, y, beta, sigma2, pi, nu):
        n = X.shape[0]
        log_probs = np.zeros((n, self.n_clusters), dtype=float)
        for k in range(self.n_clusters):
            mean_k = X @ beta[k]
            log_probs[:, k] = np.log(pi[k] + 1e-12) + self._student_t_logpdf(y, mean_k, sigma2[k], nu)
        return float(logsumexp(log_probs, axis=1).sum())

    def fit(self, X, y, n_iter: int = 3000, burn_in: int = 1000, thin: int = 1) -> StudentTMixtureResults:
        rng = default_rng(self.random_state)
        z, beta, sigma2, pi, mu, tau2, lambdas, nu = self._initialize(X, y, rng)
        kept = (n_iter - burn_in) // thin
        if kept <= 0:
            raise ValueError('n_iter must be greater than burn_in and compatible with thin.')
        beta_samples = np.zeros((kept, self.n_clusters, X.shape[1]), dtype=float)
        sigma2_samples = np.zeros((kept, self.n_clusters), dtype=float)
        pi_samples = np.zeros((kept, self.n_clusters), dtype=float)
        z_samples = np.zeros((kept, X.shape[0]), dtype=int)
        mu_samples = np.zeros((kept, X.shape[1]), dtype=float)
        tau2_samples = np.zeros((kept, X.shape[1]), dtype=float)
        cluster_sizes = np.zeros((kept, self.n_clusters), dtype=int)
        log_likelihood = np.zeros(kept, dtype=float)
        nu_samples = np.zeros(kept, dtype=float)
        accepted_nu = 0.0
        save_idx = 0
        for it in range(n_iter):
            z, _ = self._sample_z(X, y, beta, sigma2, pi, nu, rng)
            pi = self._sample_pi(z, rng)
            lambdas = self._sample_lambdas(X, y, z, beta, sigma2, nu, rng)
            beta, sigma2 = self._sample_beta_sigma2(X, y, z, lambdas, mu, tau2, rng)
            mu = self._sample_mu(beta, tau2, rng)
            tau2 = self._sample_tau2(beta, mu, rng)
            nu, accepted = self._sample_nu(nu, lambdas, rng)
            accepted_nu += accepted
            beta, sigma2, pi, z = self._order_components(beta, sigma2, pi, z)
            if it >= burn_in and (it - burn_in) % thin == 0:
                beta_samples[save_idx] = beta
                sigma2_samples[save_idx] = sigma2
                pi_samples[save_idx] = pi
                z_samples[save_idx] = z
                mu_samples[save_idx] = mu
                tau2_samples[save_idx] = tau2
                cluster_sizes[save_idx] = np.bincount(z, minlength=self.n_clusters)
                log_likelihood[save_idx] = self._log_likelihood(X, y, beta, sigma2, pi, nu)
                nu_samples[save_idx] = nu
                save_idx += 1
        return StudentTMixtureResults(
            beta_samples=beta_samples,
            sigma2_samples=sigma2_samples,
            pi_samples=pi_samples,
            z_samples=z_samples,
            mu_samples=mu_samples,
            tau2_samples=tau2_samples,
            cluster_sizes=cluster_sizes,
            log_likelihood=log_likelihood,
            nu_samples=nu_samples,
            nu_acceptance_rate=accepted_nu / n_iter,
            ordering_reference='cluster intercept',
        )
