# utils/io_utils.py
import os
import glob
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from config import DATE_COL, PRICE_COL, PRICE_FEATURES

INDEX_TICKERS = {"IHSG", "LQ45", "JKSE", "COMPOSITE"}


def _parse_market_number(value):
    """Parse numbers such as '8,225', '144.15M', or '19.69B'."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip().replace(",", "")
    if text in {"", "-", "nan", "None"}:
        return np.nan

    multiplier = 1.0
    suffix = text[-1:].upper()
    if suffix in {"K", "M", "B", "T"}:
        multiplier = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[suffix]
        text = text[:-1]

    return pd.to_numeric(text, errors="coerce") * multiplier


def _normalize_price_frame(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Normalize common OHLCV column aliases into Date, Close, High, Low, Open, Volume."""
    df = df.copy()
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]

    alias_map = {}
    if PRICE_COL not in df.columns and "Price" in df.columns:
        alias_map["Price"] = PRICE_COL
    if "Volume" not in df.columns and "Vol." in df.columns:
        alias_map["Vol."] = "Volume"
    if "Volume" not in df.columns and "Vol" in df.columns:
        alias_map["Vol"] = "Volume"
    if alias_map:
        df = df.rename(columns=alias_map)

    required = [DATE_COL, PRICE_COL] + list(PRICE_FEATURES)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: kolom wajib hilang: {missing}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

    for col in [PRICE_COL] + list(PRICE_FEATURES):
        df[col] = df[col].map(_parse_market_number)

    return df


def load_prices_from_folder(
    folder_path: str,
    tickers_filter: Optional[Sequence[str]] = None,
    skip_invalid: bool = True,
) -> pd.DataFrame:
    """Read stock CSV files from a folder and append ticker from file name."""
    wanted = {t.upper().strip() for t in tickers_filter} if tickers_filter else None
    all_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not all_files:
        raise FileNotFoundError(f"Tidak ada file CSV di folder: {folder_path}")

    frames = []
    for fp in all_files:
        ticker = os.path.splitext(os.path.basename(fp))[0].upper()
        if ticker in INDEX_TICKERS:
            print(f"[INFO] Skip indeks/benchmark dari training saham: {ticker}")
            continue
        if wanted is not None and ticker not in wanted:
            continue

        try:
            df = pd.read_csv(fp)
            df = _normalize_price_frame(df, fp)
        except Exception as exc:
            if skip_invalid:
                print(f"[WARN] Skip {ticker}: {exc}")
                continue
            raise

        df["Ticker"] = ticker
        frames.append(df)

    if not frames:
        target = f" untuk ticker {sorted(wanted)}" if wanted else ""
        raise FileNotFoundError(f"Tidak ada CSV saham valid di folder: {folder_path}{target}")

    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["Ticker", DATE_COL]).reset_index(drop=True)
    return prices


def load_sentiment(path: str) -> pd.DataFrame:
    """Membaca CSV sentimen pasar dengan format Date, Positif, Negatif, Netral."""
    df = pd.read_csv(path)
    if DATE_COL not in df.columns:
        raise ValueError(f"{path}: kolom '{DATE_COL}' tidak ditemukan")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL)

    for c in ["Positif", "Negatif", "Netral"]:
        if c not in df.columns:
            raise ValueError(f"{path}: kolom '{c}' tidak ditemukan")
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["S_net"] = df["Positif"] - df["Negatif"]
    return df


def load_price_single(path: str) -> pd.DataFrame:
    """Read one stock CSV and append ticker from file name."""
    ticker = os.path.splitext(os.path.basename(path))[0].upper()
    df = pd.read_csv(path)
    df = _normalize_price_frame(df, path)
    df["Ticker"] = ticker
    return df
