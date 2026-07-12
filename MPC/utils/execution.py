"""Execution-layer helpers: transaction cost and IDX lot rounding."""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_transaction_cost(
    previous_weights: np.ndarray,
    target_weights: np.ndarray,
    capital: float,
    buy_fee_rate: float = 0.0015,
    sell_fee_rate: float = 0.0025,
    slippage_rate: float = 0.0005,
) -> dict[str, float]:
    """Estimate one-way rebalance cost from previous to target weights."""
    prev = np.asarray(previous_weights, dtype=float).reshape(-1)
    target = np.asarray(target_weights, dtype=float).reshape(-1)
    if prev.shape != target.shape:
        raise ValueError("previous_weights dan target_weights harus sama panjang")

    delta_value = (target - prev) * float(capital)
    buy_value = float(np.clip(delta_value, 0.0, None).sum())
    sell_value = float(np.clip(-delta_value, 0.0, None).sum())
    turnover_value = buy_value + sell_value
    cost = buy_value * (buy_fee_rate + slippage_rate) + sell_value * (sell_fee_rate + slippage_rate)

    return {
        "Buy_Value_Rp": buy_value,
        "Sell_Value_Rp": sell_value,
        "Turnover_Value_Rp": turnover_value,
        "Transaction_Cost_Rp": float(cost),
        "Net_Capital_Rp": float(capital) - float(cost),
    }


def allocate_lots(
    tickers: list[str],
    target_weights: np.ndarray,
    prices: np.ndarray,
    capital: float,
    lot_size: int = 100,
) -> pd.DataFrame:
    """Round target allocations down to tradable lots and keep residual cash."""
    weights = np.asarray(target_weights, dtype=float).reshape(-1)
    px = np.asarray(prices, dtype=float).reshape(-1)
    if len(tickers) != len(weights) or len(tickers) != len(px):
        raise ValueError("tickers, target_weights, dan prices harus sama panjang")
    if np.any(px <= 0):
        raise ValueError("Semua price harus > 0")

    target_value = weights * float(capital)
    lot_value = px * int(lot_size)
    lots = np.floor(target_value / lot_value).astype(int)
    shares = lots * int(lot_size)
    realized_value = shares * px
    residual_cash = float(capital) - float(realized_value.sum())

    df = pd.DataFrame(
        {
            "Ticker": tickers,
            "Target_Weight": weights,
            "Price": px,
            "Lot_Size": int(lot_size),
            "Lots": lots,
            "Shares": shares,
            "Target_Value_Rp": target_value,
            "Executed_Value_Rp": realized_value,
            "Executed_Weight": realized_value / float(capital),
        }
    )
    df["Residual_Cash_Rp"] = residual_cash
    df["Residual_Cash_Weight"] = residual_cash / float(capital)
    return df
