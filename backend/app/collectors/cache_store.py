"""Local Parquet OHLCV normalization & atomic cache helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STANDARD_COLUMNS = ["date", "open", "high", "low", "close", "volume", "trading_value"]


def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "date" not in df.columns:
        df = df.reset_index()
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "index" in df.columns and "date" not in df.columns:
            df = df.rename(columns={"index": "date"})
        elif "날짜" in df.columns and "date" not in df.columns:
            df = df.rename(columns={"날짜": "date"})

    required = {"date", "open", "high", "low", "close", "volume"}
    if required - set(df.columns):
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    dt_series = pd.to_datetime(df["date"], errors="coerce")
    if getattr(dt_series.dt, "tz", None) is not None:
        dt_series = dt_series.dt.tz_localize(None)
    df["date"] = dt_series.dt.strftime("%Y-%m-%d")

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    valid_mask = (
        df["date"].notna()
        & np.isfinite(df["close"])
        & (df["close"] > 0)
        & np.isfinite(df["volume"])
        & (df["volume"] >= 0)
    )
    df = df.loc[valid_mask].copy()
    if df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    for col in ("open", "high", "low"):
        bad = ~np.isfinite(df[col]) | (df[col] <= 0)
        df.loc[bad, col] = df.loc[bad, "close"]

    df["high"] = np.maximum.reduce([df["high"].to_numpy(), df["open"].to_numpy(), df["close"].to_numpy()])
    df["low"] = np.minimum.reduce([df["low"].to_numpy(), df["open"].to_numpy(), df["close"].to_numpy()])
    df["trading_value"] = df["close"] * df["volume"]

    return (
        df[STANDARD_COLUMNS]
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date", ascending=True)
        .reset_index(drop=True)
    )


def load_cached_ohlcv(cache_path: Path) -> Optional[pd.DataFrame]:
    if not cache_path.exists():
        return None
    try:
        df = pd.read_parquet(cache_path)
        return df if not df.empty else None
    except Exception:
        return None


def save_ohlcv_atomic(cache_path: Path, df: pd.DataFrame) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression="zstd")
    tmp_path.replace(cache_path)
