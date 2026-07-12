"""Walk-forward backtest scaffold for prediction tables with multiple origins.

A true walk-forward run needs predictions generated at several decision dates.
The existing forward pipeline usually produces one latest decision date, so this
module validates that requirement explicitly instead of pretending a single
forward prediction is a historical walk-forward backtest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TOTAL_CAPITAL, LOOKBACK_DAYS
from optimizer.mpc import compute_dynamic_max_weight, run_mpc
from utils.data_loader import load_historical_returns_matrix


RETURN_COLUMNS = [
    "Pred_End_Return_Kalman_Pct",
    "Pred_Return_Pct",
    "Pred_End_Return_Raw_Pct",
]
CONFIDENCE_COLUMNS = ["Confidence_Score", "Selected_Test_DA", "Test_DA"]


def validate_walk_forward_ready(
    prediction_table: pd.DataFrame,
    origin_col: str = "Origin_Date",
) -> None:
    """Raise a clear error if prediction table is not multi-origin."""
    if origin_col not in prediction_table.columns:
        raise ValueError(
            f"Walk-forward butuh kolom '{origin_col}'. "
            "Prediksi forward satu tanggal belum cukup untuk backtest historis."
        )
    origins = pd.to_datetime(prediction_table[origin_col], errors="coerce").dropna().unique()
    if len(origins) < 2:
        raise ValueError(
            "Walk-forward butuh minimal 2 Origin_Date berbeda. "
            f"Ditemukan {len(origins)} origin."
        )


def _pick_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        raise ValueError(f"Kolom {label} tidak ditemukan. Kandidat: {candidates}")
    return col


def run_walk_forward_from_prediction_table(
    prediction_table: pd.DataFrame,
    H: int = 22,
    capital: float = TOTAL_CAPITAL,
    top_n: int = 5,
    origin_col: str = "Origin_Date",
) -> pd.DataFrame:
    """Run MPC independently for each prediction origin in a multi-origin table."""
    validate_walk_forward_ready(prediction_table, origin_col=origin_col)
    ret_col = _pick_column(prediction_table, RETURN_COLUMNS, "return prediksi")
    conf_col = _pick_column(prediction_table, CONFIDENCE_COLUMNS, "confidence")

    df = prediction_table.copy()
    df = df[df["H_FWD"] == H].copy() if "H_FWD" in df.columns else df
    df[origin_col] = pd.to_datetime(df[origin_col], errors="coerce")
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df[ret_col] = pd.to_numeric(df[ret_col], errors="coerce")
    df[conf_col] = pd.to_numeric(df[conf_col], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    df = df.dropna(subset=[origin_col, "Ticker", ret_col])

    rows = []
    previous_weight_by_ticker: dict[str, float] = {}
    for origin, group in df.groupby(origin_col):
        ranked = group.sort_values([conf_col, ret_col], ascending=[False, False]).head(top_n)
        tickers = ranked["Ticker"].tolist()
        r_simple = ranked[ret_col].to_numpy(dtype=float) / 100.0
        r_adj = np.log1p(r_simple).reshape(-1, 1) * ranked[conf_col].to_numpy(dtype=float).reshape(-1, 1)
        conf = ranked[conf_col].to_numpy(dtype=float).reshape(-1, 1)

        hist = load_historical_returns_matrix(tickers, lookback_days=LOOKBACK_DAYS)
        covariance = None
        if hist is not None:
            covariance = hist.reindex(columns=tickers, fill_value=0.0).cov().to_numpy()

        previous = np.array([previous_weight_by_ticker.get(t, 0.0) for t in tickers])
        weights = run_mpc(
            r_pred=r_adj,
            tickers=tickers,
            confidence=conf,
            max_weight=compute_dynamic_max_weight(len(tickers)),
            covariance=covariance,
            previous_weight=previous,
        )
        previous_weight_by_ticker = dict(zip(tickers, weights))

        rows.append(
            {
                "Origin_Date": pd.Timestamp(origin),
                "H_FWD": H,
                "N_Assets": len(tickers),
                "Tickers": " ".join(tickers),
                "Weight_Sum": float(weights.sum()),
                "Cash_Weight": max(0.0, 1.0 - float(weights.sum())),
                "Expected_Return_Adj_Pct": (np.exp(float(np.sum(weights * r_adj.flatten()))) - 1.0) * 100,
                "Capital_Rp": capital,
            }
        )

    return pd.DataFrame(rows).sort_values("Origin_Date").reset_index(drop=True)
