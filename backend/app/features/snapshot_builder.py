"""Event snapshot extractor applying pre-filters (OBV breakout + TV20 uptrend) and EMA features."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from app.config import PipelineConfig
from app.features.indicators import classify_ma_alignment, compute_obv_and_breakouts, zscore_series_1d


def extract_ticker_snapshots(
    ohlcv_df: pd.DataFrame,
    *,
    market: str,
    ticker: str,
    name: str,
    regime_df: Optional[pd.DataFrame],
    cfg: PipelineConfig,
    min_date: Optional[str] = None,
) -> pd.DataFrame:
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame()

    df = ohlcv_df.sort_values("date", ascending=True).reset_index(drop=True)
    n = len(df)
    if n < cfg.shape_window_bars:
        return pd.DataFrame()

    dates = df["date"].astype(str).to_numpy()
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    volumes = df["volume"].to_numpy(dtype=np.float64)
    trading_values = closes * volumes

    obv_pack = compute_obv_and_breakouts(
        closes,
        volumes,
        obv_period=cfg.obv_period,
        signal_period=cfg.obv_signal_period,
        mode=cfg.obv_mode,
        lookback_bars=cfg.obv_breakout_lookback_bars,
    )
    obv = obv_pack["obv"]
    obv_sig = obv_pack["signal"]
    days_since_bo = obv_pack["days_since_breakout"]

    cond_obv = np.isfinite(obv) & np.isfinite(obv_sig) & (days_since_bo >= 0) & (days_since_bo <= cfg.obv_breakout_lookback_bars)

    tv_ma20 = pd.Series(trading_values).rolling(window=cfg.tv_ma_period, min_periods=cfg.tv_ma_period).mean().to_numpy(dtype=np.float64)
    lag = cfg.tv_trend_lag_bars
    tv_ma20_prev = np.full(n, np.nan, dtype=np.float64)
    if n > lag:
        tv_ma20_prev[lag:] = tv_ma20[:-lag]

    cond_tv = np.isfinite(tv_ma20) & np.isfinite(tv_ma20_prev) & (tv_ma20_prev > 0.0) & (tv_ma20 > tv_ma20_prev)

    w_shape = cfg.shape_window_bars
    obv_60_valid = pd.Series(obv).rolling(window=w_shape, min_periods=w_shape).count().to_numpy() == w_shape
    idx_arr = np.arange(n)
    cond_window = (idx_arr >= w_shape - 1) & obv_60_valid

    candidate_mask = cond_obv & cond_tv & cond_window
    if min_date is not None:
        candidate_mask = candidate_mask & (dates >= str(min_date))

    candidate_indices = np.flatnonzero(candidate_mask)
    if len(candidate_indices) == 0:
        return pd.DataFrame()

    high_250 = pd.Series(highs).rolling(window=cfg.pos_52w_bars, min_periods=w_shape).max().to_numpy(dtype=np.float64)
    low_250 = pd.Series(lows).rolling(window=cfg.pos_52w_bars, min_periods=w_shape).min().to_numpy(dtype=np.float64)
    span_250 = high_250 - low_250
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_52w_pct = np.where(span_250 > 0, np.clip((closes - low_250) / span_250 * 100.0, 0.0, 100.0), 50.0)

    ma_map: dict[int, np.ndarray] = {}
    disp_map: dict[int, np.ndarray] = {}
    close_series = pd.Series(closes)
    for p in cfg.ma_periods:
        ma_arr = close_series.ewm(span=p, adjust=False, min_periods=p).mean().to_numpy(dtype=np.float64)
        ma_map[p] = ma_arr
        with np.errstate(divide="ignore", invalid="ignore"):
            disp_map[p] = np.where(np.isfinite(ma_arr) & (ma_arr > 0), (closes / ma_arr - 1.0) * 100.0, np.nan)

    # Fast, pandas-3.0-safe backward as-of join using ISO YYYY-MM-DD searchsorted (zero lookahead)
    if regime_df is not None and not regime_df.empty:
        right_reg = regime_df.sort_values("date", ascending=True).reset_index(drop=True)
        r_dates = right_reg["date"].astype(str).to_numpy()
        r_labels = right_reg["market_regime"].astype(str).to_numpy()
        r_codes = pd.to_numeric(right_reg["market_regime_code"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        r_pos = np.searchsorted(r_dates, dates, side="right") - 1
        valid_r = r_pos >= 0
        safe_pos = np.maximum(r_pos, 0)
        regime_label_arr = np.where(valid_r, r_labels[safe_pos], "UNKNOWN")
        regime_code_arr = np.where(valid_r, r_codes[safe_pos], np.int8(0)).astype(np.int8)
    else:
        regime_label_arr = np.full(n, "UNKNOWN", dtype=object)
        regime_code_arr = np.zeros(n, dtype=np.int8)

    records: list[dict[str, Any]] = []
    mkt_upper = market.upper()
    max_h = max(cfg.future_horizons)

    for t in candidate_indices.tolist():
        dt_str = str(dates[t])
        c_now = float(closes[t])

        close_win_60 = closes[t - w_shape + 1 : t + 1]
        price_z60 = zscore_series_1d(close_win_60)
        ret_60d_pct = (c_now / float(close_win_60[0]) - 1.0) * 100.0
        ret_20d_pct = (c_now / float(closes[t - 19]) - 1.0) * 100.0 if t >= 19 else np.nan
        ret_5d_pct = (c_now / float(closes[t - 4]) - 1.0) * 100.0 if t >= 4 else np.nan

        ma_ordered = [float(ma_map[p][t]) for p in cfg.ma_periods]
        has_ma520 = bool(np.isfinite(ma_map[520][t]))
        align_code, align_label, align_score = classify_ma_alignment(ma_ordered, has_ma520=has_ma520)

        obv_win_60 = obv[t - w_shape + 1 : t + 1]
        obv_z60 = zscore_series_1d(obv_win_60)
        obv_curr = float(obv[t])
        sig_curr = float(obv_sig[t])
        safe_denom = max(abs(sig_curr), float(np.std(obv_win_60, ddof=0)) * 0.1, 1.0)
        obv_sig_ratio = float(np.clip(1.0 + (obv_curr - sig_curr) / safe_denom, -10.0, 10.0))

        fwd_fields: dict[str, float] = {}
        for h in cfg.future_horizons:
            if t + h < n:
                fwd_close = float(closes[t + h])
                max_high = float(np.max(highs[t + 1 : t + h + 1]))
                min_low = float(np.min(lows[t + 1 : t + h + 1]))
                fwd_fields[f"fwd_ret_{h}d_pct"] = round((fwd_close / c_now - 1.0) * 100.0, 4)
                fwd_fields[f"fwd_mfe_{h}d_pct"] = round(max(0.0, (max_high / c_now - 1.0) * 100.0), 4)
                fwd_fields[f"fwd_mae_{h}d_pct"] = round(min(0.0, (min_low / c_now - 1.0) * 100.0), 4)
            else:
                fwd_fields[f"fwd_ret_{h}d_pct"] = np.nan
                fwd_fields[f"fwd_mfe_{h}d_pct"] = np.nan
                fwd_fields[f"fwd_mae_{h}d_pct"] = np.nan

        records.append(
            {
                "market": mkt_upper,
                "ticker": ticker,
                "name": name,
                "date": dt_str,
                "bars_since_listing": int(t + 1),
                "close": round(c_now, 4),
                "price_zscore_60d": price_z60.tolist(),
                "return_5d_pct": round(float(ret_5d_pct), 4) if np.isfinite(ret_5d_pct) else np.nan,
                "return_20d_pct": round(float(ret_20d_pct), 4) if np.isfinite(ret_20d_pct) else np.nan,
                "return_60d_pct": round(float(ret_60d_pct), 4),
                "pos_52w_pct": round(float(pos_52w_pct[t]), 4),
                "ma20_disparity_pct": round(float(disp_map[20][t]), 4) if np.isfinite(disp_map[20][t]) else np.nan,
                "ma60_disparity_pct": round(float(disp_map[60][t]), 4) if np.isfinite(disp_map[60][t]) else np.nan,
                "ma120_disparity_pct": round(float(disp_map[120][t]), 4) if np.isfinite(disp_map[120][t]) else np.nan,
                "ma200_disparity_pct": round(float(disp_map[200][t]), 4) if np.isfinite(disp_map[200][t]) else np.nan,
                "ma520_disparity_pct": round(float(disp_map[520][t]), 4) if np.isfinite(disp_map[520][t]) else np.nan,
                "has_ma520": has_ma520,
                "ma_alignment_code": int(align_code),
                "ma_alignment_label": align_label,
                "ma_alignment_score": float(align_score),
                "obv_zscore_60d": obv_z60.tolist(),
                "obv_signal_ratio": round(obv_sig_ratio, 4),
                "days_since_obv_breakout": int(days_since_bo[t]),
                "market_regime": str(regime_label_arr[t]),
                "market_regime_code": int(regime_code_arr[t]),
                **fwd_fields,
                "has_full_future_60d": bool(t + max_h < n),
            }
        )

    return pd.DataFrame(records)
