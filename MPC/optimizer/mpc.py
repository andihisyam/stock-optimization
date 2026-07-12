"""
optimizers/mpc.py
=================
Model Predictive Control (MPC) untuk optimasi bobot portofolio.

Formulasi masalah:
    min  u^T (Q + R) u  +  2 f^T u  -  lambda * r^T u
    s.t. sum(u) = 1
         u >= MIN_WEIGHT
         u_i <= MAX_WEIGHT * (0.5 + 0.5 * conf_i)   â† adaptif per saham

Dimana:
    u      = vektor bobot portofolio (variabel keputusan)
    Q      = matriks state-cost (Q_SCALE * I)
    R      = matriks control-cost (R_SCALE * I)
    f      = -Q @ r_pred  (arah minimisasi)
    r_pred = adjusted predicted return per saham
    conf_i = confidence score saham ke-i

Batas bobot atas bersifat adaptif: saham dengan confidence tinggi
boleh mendapat alokasi lebih besar, dan sebaliknya.
"""

import numpy as np
import cvxpy as cp
from typing import List, Optional

from config import (
    Q_SCALE,
    R_SCALE,
    MIN_WEIGHT,
    MAX_WEIGHT,
    LAMBDA_RETURN,
)


# ============================================================
# MPC OPTIMIZER
# ============================================================

def run_mpc(
    r_pred:        np.ndarray,
    tickers:       List[str],
    confidence:    Optional[np.ndarray] = None,
    max_weight:    float = MAX_WEIGHT,
    lambda_return: float = LAMBDA_RETURN,
    covariance:    Optional[np.ndarray] = None,
    previous_weight: Optional[np.ndarray] = None,
    risk_aversion: Optional[float] = None,
    turnover_penalty: Optional[float] = None,
    allow_cash: Optional[bool] = None,
) -> np.ndarray:
    """
    Optimasi bobot portofolio long-only satu periode.

    Objective:
        minimize risk_aversion * w.T Sigma w
               - lambda_return * mu.T w
               + turnover_penalty * ||w - w_prev||^2

    Jika allow_cash=True, constraint menjadi sum(w) <= 1 dan sisa bobot dianggap kas.
    """
    try:
        from config import ALLOW_CASH, RISK_AVERSION, TURNOVER_PENALTY
    except Exception:
        ALLOW_CASH, RISK_AVERSION, TURNOVER_PENALTY = True, Q_SCALE, R_SCALE

    n = len(tickers)
    mu = np.asarray(r_pred, dtype=float).reshape(n, 1)
    conf_vec = None if confidence is None else np.clip(np.asarray(confidence, dtype=float).reshape(n), 0.0, 1.0)

    if covariance is None:
        sigma = np.eye(n) * max(float(np.nanvar(mu)), 1e-6)
    else:
        sigma = np.asarray(covariance, dtype=float)
        if sigma.shape != (n, n):
            raise ValueError(f"Covariance shape harus {(n, n)}, dapat {sigma.shape}")
        sigma = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
        sigma = (sigma + sigma.T) / 2.0
        sigma += np.eye(n) * 1e-8

    w_prev = (
        np.zeros((n, 1), dtype=float)
        if previous_weight is None
        else np.asarray(previous_weight, dtype=float).reshape(n, 1)
    )

    risk_coef = float(RISK_AVERSION if risk_aversion is None else risk_aversion)
    turnover_coef = float(TURNOVER_PENALTY if turnover_penalty is None else turnover_penalty)
    use_cash = bool(ALLOW_CASH if allow_cash is None else allow_cash)

    u = cp.Variable((n, 1))
    objective = cp.Minimize(
        risk_coef * cp.quad_form(u, sigma)
        - lambda_return * (mu.T @ u)
        + turnover_coef * cp.sum_squares(u - w_prev)
    )

    max_weight_vec = _compute_adaptive_weights(n, max_weight, conf_vec, require_full_investment=not use_cash)

    constraints = [
        u >= MIN_WEIGHT,
        u <= max_weight_vec.reshape(-1, 1),
    ]
    constraints.append(cp.sum(u) <= 1 if use_cash else cp.sum(u) == 1)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ["optimal", "optimal_inaccurate"] or u.value is None:
        raise ValueError(
            f"Optimasi portofolio gagal untuk {len(tickers)} saham: status = {prob.status}\n"
            f"Coba turunkan MIN_CONFIDENCE atau naikkan MAX_WEIGHT di config.py"
        )

    w = np.maximum(u.value.flatten(), 0.0)
    if not use_cash and w.sum() > 0:
        w = w / w.sum()
    return w

# ============================================================
# HELPER INTERNAL
# ============================================================

def _compute_adaptive_weights(
    n:          int,
    max_weight: float,
    confidence: Optional[np.ndarray],
    require_full_investment: bool = True,
) -> np.ndarray:
    """
    Hitung batas atas bobot per saham secara adaptif.

    Formula: max_w_i = max_weight * (0.5 + 0.5 * confidence_i)
      - confidence = 1.0 â†’ batas atas = max_weight          (penuh)
      - confidence = 0.5 â†’ batas atas = max_weight * 0.75   (dikurangi)
      - confidence = 0.0 â†’ batas atas = max_weight * 0.5    (setengah)

    Jika total cap < 1.0 (tidak feasible karena terlalu ketat),
    semua batas dinaikkan proporsional agar sum(max_w) >= 1.

    Return
    ------
    max_weight_vec : (N,) array batas atas per saham
    """
    if confidence is None:
        max_weight_vec = np.full(n, max_weight)
        if require_full_investment and float(np.sum(max_weight_vec)) < 1.0:
            max_weight_vec *= 1.0 / float(np.sum(max_weight_vec))
        return max_weight_vec

    conf_vec       = np.clip(confidence.reshape(-1), 0.0, 1.0)
    max_weight_vec = max_weight * (0.5 + 0.5 * conf_vec)

    # Pastikan problem feasible: total cap harus >= 1
    cap_sum = float(np.sum(max_weight_vec))
    if require_full_investment and cap_sum < 1.0:
        print(
            f"[WARN] Total cap bobot = {cap_sum:.3f} < 1.0 â€” "
            f"dinaikkan proporsional agar feasible"
        )
        max_weight_vec *= 1.0 / cap_sum

    return max_weight_vec


def compute_dynamic_max_weight(n_assets: int, base_max: float = MAX_WEIGHT) -> float:
    """
    Hitung MAX_WEIGHT dinamis berdasarkan jumlah aset yang diseleksi.

    Memastikan batas atas tidak terlalu ketat saat jumlah aset sedikit.
    Contoh: 4 saham â†’ minimal 25% per saham agar bisa sum = 1.

    Parameter
    ---------
    n_assets : jumlah saham dalam portofolio
    base_max : nilai MAX_WEIGHT dari config

    Return
    ------
    max_weight yang dipakai (maks dari base_max dan 1/n_assets)
    """
    if n_assets <= 0:
        return base_max
    return max(base_max, 1.0 / n_assets)

