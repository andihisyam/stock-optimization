"""Universe validation helpers for MPC experiments."""

from __future__ import annotations

import os
from typing import Iterable

import pandas as pd

from config import ACTUAL_BASE_DIR, HISTORICAL_BASE_DIR
from utils.data_loader import load_actual_prices, load_price_csv


def audit_common_universe(
    tickers: Iterable[str],
    H: int,
    min_actual_days: int | None = None,
    historical_base_dir: str = HISTORICAL_BASE_DIR,
) -> pd.DataFrame:
    """Return availability audit for predicted, actual, and historical data."""
    min_days = int(min_actual_days or H)
    rows = []

    for raw_ticker in tickers:
        ticker = str(raw_ticker).upper().strip()
        actual_df = load_actual_prices(ticker, H)
        hist_path = os.path.join(historical_base_dir, f"{ticker}.csv")
        hist_df = load_price_csv(hist_path)

        actual_days = 0 if actual_df is None else len(actual_df)
        hist_days = 0 if hist_df is None else len(hist_df)
        rows.append(
            {
                "Ticker": ticker,
                "Has_Actual": actual_days >= min_days,
                "Actual_Days": actual_days,
                "Has_Historical": hist_days > 0,
                "Historical_Days": hist_days,
                "In_Common_Universe": actual_days >= min_days and hist_days > 0,
            }
        )

    return pd.DataFrame(rows).drop_duplicates(subset=["Ticker"]).reset_index(drop=True)


def filter_common_universe(
    tickers: Iterable[str],
    H: int,
    min_actual_days: int | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Keep only tickers with enough actual prices and historical data."""
    audit = audit_common_universe(tickers, H, min_actual_days=min_actual_days)
    valid = audit.loc[audit["In_Common_Universe"], "Ticker"].tolist()
    return valid, audit
