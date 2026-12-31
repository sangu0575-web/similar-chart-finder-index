"""Vectorized technical indicators for OBV(70,20), EMA moving averages, 52W range, and market regime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def zscore_series_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=0))
    if not np.isfinite(std) or std <= 1e-12:
        return np.zeros(len(x), dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)


def compute_obv_and_breakouts(
    closes: np.ndarray,
    volumes: np.ndarray,
    *,
    obv_period: int = 70,
    signal_period: int = 20,
    mode: str = "rolling",
    lookback_bars: int = 20,
) -> dict[str, np.ndarray]:
    n = len(closes)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int32)
        return {
            "obv": empty_f,
            "signal": empty_f,
            "breakout_mask": empty_b,
            "days_since_breakout": empty_i,
            "breakout_count_window": empty_i,
        }

    signed_vol = np.zeros(n, dtype=np.float64)
    if n > 1:
        diffs = np.diff(closes)
        signed_vol[1:] = np.where(diffs > 0, volumes[1:], np.where(diffs < 0, -volumes[1:], 0.0))

    if mode == "rolling":
        obv = pd.Series(signed_vol).rolling(window=obv_period, min_periods=obv_period).sum().to_numpy(dtype=np.float64)
    else:
        obv = np.cumsum(signed_vol, dtype=np.float64)
        if n < obv_period:
            obv[:] = np.nan
        else:
            obv[: obv_period - 1] = np.nan

    signal = pd.Series(obv).rolling(window=signal_period, min_periods=signal_period).mean().to_numpy(dtype=np.float64)

    breakout_mask = np.zeros(n, dtype=bool)
    if n > 1:
        prev_obv, prev_sig = obv[:-1], signal[:-1]
        curr_obv, curr_sig, curr_vol = obv[1:], signal[1:], volumes[1:]
        valid = np.isfinite(prev_obv) & np.isfinite(prev_sig) & np.isfinite(curr_obv) & np.isfinite(curr_sig) & (curr_vol > 0)
        breakout_mask[1:] = valid & (prev_obv <= prev_sig) & (curr_obv > curr_sig)

    idx_arr = np.arange(n, dtype=np.int64)
    last_breakout_idx = np.maximum.accumulate(np.where(breakout_mask, idx_arr, -1))
    days_since_breakout = np.where(last_breakout_idx >= 0, idx_arr - last_breakout_idx, -1).astype(np.int32)
    breakout_count_window = (
        pd.Series(breakout_mask.astype(np.int32)).rolling(window=lookback_bars + 1, min_periods=1).sum().to_numpy(dtype=np.int32)
    )
    return {
        "obv": obv,
        "signal": signal,
        "breakout_mask": breakout_mask,
        "days_since_breakout": days_since_breakout,
        "breakout_count_window": breakout_count_window,
    }


def classify_ma_alignment(ma_values_ordered: list[float], has_ma520: bool) -> tuple[int, str, float]:
    valid = [float(v) for v in ma_values_ordered if np.isfinite(v)]
    k = len(valid)
    if k < 2:
        return 0, "INSUFFICIENT_MA", 0.0

    bull_pairs = 0
    bear_pairs = 0
    total_pairs = 0
    for i in range(k):
        for j in range(i + 1, k):
            total_pairs += 1
            if valid[i] > valid[j]:
                bull_pairs += 1
            elif valid[i] < valid[j]:
                bear_pairs += 1
    score = (bull_pairs - bear_pairs) / total_pairs if total_pairs > 0 else 0.0

    all_strictly_bull = all(valid[i] > valid[i + 1] for i in range(k - 1))
    all_strictly_bear = all(valid[i] < valid[i + 1] for i in range(k - 1))

    if k >= 3 and all_strictly_bull:
        return 2, ("FULL_BULL" if has_ma520 and k == 5 else "PARTIAL_BULL_NO520"), round(score, 4)
    if k >= 3 and all_strictly_bear:
        return -2, ("FULL_BEAR" if has_ma520 and k == 5 else "PARTIAL_BEAR_NO520"), round(score, 4)
    if k >= 3 and (valid[0] > valid[1] > valid[2]):
        return 1, "SHORT_BULL", round(score, 4)
    if k >= 3 and (valid[0] < valid[1] < valid[2]):
        return -1, "SHORT_BEAR", round(score, 4)
    return 0, "MIXED", round(score, 4)


def build_market_regime_table(
    index_df: pd.DataFrame,
    *,
    short_ma: int = 20,
    long_ma: int = 60,
    benchmark_name: str = "INDEX",
) -> pd.DataFrame:
    if index_df is None or index_df.empty:
        return pd.DataFrame(columns=["date", "benchmark", "index_above_ma20", "index_above_ma60", "market_regime", "market_regime_code"])

    df = index_df.sort_values("date", ascending=True).reset_index(drop=True).copy()
    closes = df["close"].astype("float64")
    ma_s = closes.ewm(span=short_ma, adjust=False, min_periods=short_ma).mean()
    ma_l = closes.ewm(span=long_ma, adjust=False, min_periods=long_ma).mean()

    valid = ma_s.notna() & ma_l.notna()
    above_s = closes > ma_s
    above_l = closes > ma_l

    regimes: list[Any] = []
    codes: list[int] = []
    for v, a_s, a_l in zip(valid.tolist(), above_s.tolist(), above_l.tolist()):
        if not v:
            regimes.append("UNKNOWN")
            codes.append(0)
        elif a_s and a_l:
            regimes.append("강세장")
            codes.append(1)
        elif (not a_s) and (not a_l):
            regimes.append("약세장")
            codes.append(-1)
        else:
            regimes.append("혼조세")
            codes.append(0)

    return pd.DataFrame(
        {
            "date": df["date"].astype(str),
            "benchmark": benchmark_name,
            "index_above_ma20": above_s.where(valid, False).astype(bool),
            "index_above_ma60": above_l.where(valid, False).astype(bool),
            "market_regime": regimes,
            "market_regime_code": np.asarray(codes, dtype=np.int8),
        }
    )
