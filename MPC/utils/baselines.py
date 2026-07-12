"""Baseline portfolio strategies for comparison against MPC."""

from __future__ import annotations

import numpy as np
import cvxpy as cp


def equal_weight(n_assets: int) -> np.ndarray:
    """Fully invested equal-weight portfolio."""
    if n_assets <= 0:
        raise ValueError("n_assets harus > 0")
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def cash_weight(n_assets: int) -> np.ndarray:
    """All-cash baseline represented as zero asset weights."""
    if n_assets <= 0:
        raise ValueError("n_assets harus > 0")
    return np.zeros(n_assets, dtype=float)


def minimum_variance_weights(
    covariance: np.ndarray,
    max_weight: float = 1.0,
    allow_cash: bool = False,
) -> np.ndarray:
    """Long-only minimum-variance baseline."""
    sigma = np.asarray(covariance, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError("covariance harus matriks persegi")

    n_assets = sigma.shape[0]
    sigma = sigma + np.eye(n_assets) * 1e-8
    w = cp.Variable(n_assets)
    constraints = [w >= 0, w <= float(max_weight)]
    constraints.append(cp.sum(w) <= 1.0 if allow_cash else cp.sum(w) == 1.0)
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, sigma)), constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    if w.value is None:
        return cash_weight(n_assets) if allow_cash else equal_weight(n_assets)

    weights = np.clip(np.asarray(w.value, dtype=float), 0.0, float(max_weight))
    total = weights.sum()
    if not allow_cash and total > 0:
        weights = weights / total
    return weights


def naive_mean_variance_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    risk_aversion: float = 1.0,
    max_weight: float = 1.0,
    allow_cash: bool = True,
) -> np.ndarray:
    """Simple mean-variance baseline without MPC confidence dynamics."""
    mu = np.asarray(expected_returns, dtype=float).reshape(-1)
    sigma = np.asarray(covariance, dtype=float)
    if sigma.shape != (len(mu), len(mu)):
        raise ValueError("Dimensi expected_returns dan covariance tidak cocok")

    sigma = sigma + np.eye(len(mu)) * 1e-8
    w = cp.Variable(len(mu))
    objective = cp.Minimize(float(risk_aversion) * cp.quad_form(w, sigma) - mu @ w)
    constraints = [w >= 0, w <= float(max_weight)]
    constraints.append(cp.sum(w) <= 1.0 if allow_cash else cp.sum(w) == 1.0)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    if w.value is None:
        return cash_weight(len(mu)) if allow_cash else equal_weight(len(mu))

    weights = np.clip(np.asarray(w.value, dtype=float), 0.0, float(max_weight))
    total = weights.sum()
    if not allow_cash and total > 0:
        weights = weights / total
    return weights


def build_baseline_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray | None,
    max_weight: float = 1.0,
) -> dict[str, np.ndarray]:
    """Create standard baselines available for the current asset universe."""
    n_assets = len(np.asarray(expected_returns).reshape(-1))
    baselines = {
        "Cash": cash_weight(n_assets),
        "EqualWeight": equal_weight(n_assets),
    }
    if covariance is not None:
        baselines["MinVariance"] = minimum_variance_weights(covariance, max_weight=max_weight)
        baselines["NaiveMeanVariance"] = naive_mean_variance_weights(
            expected_returns,
            covariance,
            max_weight=max_weight,
        )
    return baselines
