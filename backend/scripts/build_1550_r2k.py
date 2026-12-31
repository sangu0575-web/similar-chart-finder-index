#!/usr/bin/env python3
"""Crash-proof low-RAM 1,550-stock (KR 400 + US 800 + Russell 2000 liquid 350) 10Y EMA bundle builder."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import gc
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request

import faiss
import numpy as np
import pandas as pd
import yfinance as yf

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.collectors.cache_store import load_cached_ohlcv, normalize_ohlcv_df, save_ohlcv_atomic
from app.collectors.universe import fetch_kr_universe_with_board, fetch_us_universe_live
from app.collectors.us_collector import _extract_ticker_df_from_batch
from app.config import (
    COMPACT_BUNDLE_PATH,
    COMPACT_DIR,
    COMPACT_MANIFEST_PATH,
    PipelineConfig,
    RAW_INDEX_DIR,
    RAW_KR_DIR,
    RAW_US_DIR,
)
from app.features.indicators import build_market_regime_table
from app.features.snapshot_builder import extract_ticker_snapshots
from app.indexing.compact_store import (
    COMPACT_CATEGORY_COLS,
    COMPACT_KEEP_COLS,
    COMPACT_REQUIRED_FILES,
    dequantize_zscore_i8,
    pack_compact_bundle,
    quantize_zscore_i8,
)
from app.indexing.faiss_indexer import (
    ROBUST_SCALAR_COLS,
    _build_adaptive_combined_index,
    _fit_robust_stats,
    _l2_normalize_rows,
    _transform_robust_col,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_1550_r2k")

IWM_CSV_URL = (
    "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
    "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
)
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
USER_AGENT = "SimilarChartFinder/1.0 (quant-research-pipeline; contact@similar-chart-finder.local)"


def _is_clean_us_common_symbol(sym: str) -> bool:
    if not re.fullmatch(r"[A-Z]{1,5}", sym):
        return False
    if len(sym) == 5 and sym.endswith(("W", "U", "R", "Y", "F", "Q")):
        return False
    return True


def _http_get_text(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/csv,application/json,text/plain,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_russell_2000_candidates(exclude_tickers: set[str], pool_target: int = 750) -> dict[str, str]:
    candidates: list[tuple[float, str, str]] = []
    seen: set[str] = set(exclude_tickers)

    try:
        csv_text = _http_get_text(IWM_CSV_URL, timeout=30)
        lines = csv_text.splitlines()
        header_idx = None
        for idx, line in enumerate(lines[:40]):
            cleaned = line.lstrip("\ufeff").strip().strip('"')
            if cleaned.startswith("Ticker,") or cleaned.startswith('Ticker","'):
                header_idx = idx
                break

        if header_idx is not None:
            table_text = "\n".join(lines[header_idx:]).lstrip("\ufeff")
            reader = csv.DictReader(io.StringIO(table_text))
            for row in reader:
                raw_tkr = str(row.get("Ticker") or "").strip().upper()
                if not raw_tkr or raw_tkr == "-":
                    continue
                asset_cls = str(row.get("Asset Class") or "Equity").strip().lower()
                if asset_cls and "equity" not in asset_cls:
                    continue
                if not _is_clean_us_common_symbol(raw_tkr) or raw_tkr in seen:
                    continue
                name = str(row.get("Name") or raw_tkr).strip()
                wt_raw = str(row.get("Weight (%)") or row.get("Market Value") or "0").replace(",", "").strip()
                try:
                    wt = float(wt_raw)
                except ValueError:
                    wt = 0.0
                seen.add(raw_tkr)
                candidates.append((wt, raw_tkr, name.title() if name.isupper() else name))
        logger.info("Parsed %d non-overlapping Russell 2000 (IWM) equity candidates from iShares CSV.", len(candidates))
    except Exception as exc:
        logger.warning("iShares IWM CSV fetch warning (%s); supplementing with SEC small-cap band.", exc)

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: dict[str, str] = {tkr: nm for _, tkr, nm in candidates[:pool_target]}

    if len(selected) < pool_target:
        try:
            sec_text = _http_get_text(SEC_TICKERS_URL, timeout=20)
            payload = json.loads(sec_text)
            for entry in list(payload.values())[800:3200]:
                if len(selected) >= pool_target:
                    break
                tkr = str(entry.get("ticker", "")).strip().upper()
                title = str(entry.get("title", "")).strip()
                if not _is_clean_us_common_symbol(tkr) or tkr in seen:
                    continue
                seen.add(tkr)
                selected[tkr] = title.title() if title.isupper() else (title or tkr)
            logger.info("After SEC small-cap supplement: %d small-cap candidates ready.", len(selected))
        except Exception as exc:
            logger.warning("SEC small-cap supplement warning: %s", exc)

    return selected


def select_top_liquid_russell_tickers(
    candidates: dict[str, str],
    *,
    pick_count: int = 350,
    batch_size: int = 100,
) -> dict[str, str]:
    syms = list(candidates.keys())
    if len(syms) <= pick_count:
        return candidates

    end_dt = date.today() + timedelta(days=1)
    start_dt = date.today() - timedelta(days=50)
    scored: list[tuple[float, str]] = []

    logger.info("Ranking %d Russell 2000 candidates by 20D trading value...", len(syms))
    for i in range(0, len(syms), batch_size):
        chunk = syms[i : i + batch_size]
        try:
            raw = yf.download(
                tickers=chunk,
                start=start_dt.strftime("%Y-%m-%d"),
                end=end_dt.strftime("%Y-%m-%d"),
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            single = len(chunk) == 1
            for sym in chunk:
                sub = _extract_ticker_df_from_batch(raw, sym, single_mode=single)
                norm = normalize_ohlcv_df(sub)
                if norm.empty or len(norm) < 15:
                    continue
                tail = norm.tail(20)
                last_close = float(tail["close"].iloc[-1])
                if not np.isfinite(last_close) or last_close < 1.0:
                    continue
                tv20 = float((tail["close"] * tail["volume"]).mean())
                if np.isfinite(tv20) and tv20 > 0:
                    scored.append((tv20, sym))
        except Exception as exc:
            logger.warning("Liquidity scan batch %d warning: %s", i, exc)

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = {sym: candidates[sym] for _, sym in scored[:pick_count]}
    if len(chosen) < pick_count:
        for sym, nm in candidates.items():
            if len(chosen) >= pick_count:
                break
            chosen.setdefault(sym, nm)
    if scored and chosen:
        logger.info(
            "Selected %d Russell 2000 liquid small-caps ($%.1fM/day ~ $%.1fM/day).",
            len(chosen),
            scored[min(len(scored), pick_count) - 1][0] / 1e6,
            scored[0][0] / 1e6,
        )
    return chosen


def ensure_kr_ohlcv_cached(
    kr_map: dict[str, str],
    kr_boards: dict[str, str],
    *,
    start_str: str,
    end_str: str,
    min_cached_bars: int = 120,
    batch_size: int = 60,
) -> None:
    RAW_KR_DIR.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for c in kr_map:
        df = load_cached_ohlcv(RAW_KR_DIR / f"{c}.parquet")
        if df is None or len(df) < min_cached_bars:
            missing.append(c)
    if not missing:
        logger.info("All %d KR parquets already cached.", len(kr_map))
        return

    logger.info("Downloading 12Y adjusted OHLCV for %d KR tickers via board-aware yfinance...", len(missing))
    fallback: list[tuple[str, str]] = []
    for i in range(0, len(missing), batch_size):
        chunk = missing[i : i + batch_size]
        sym_map = {f"{c}.{kr_boards.get(c, 'KS')}": c for c in chunk}
        try:
            raw = yf.download(
                tickers=list(sym_map.keys()),
                start=start_str,
                end=end_str,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            single = len(sym_map) == 1
            for yf_sym, code in sym_map.items():
                norm = normalize_ohlcv_df(_extract_ticker_df_from_batch(raw, yf_sym, single_mode=single))
                if not norm.empty and len(norm) >= 60:
                    save_ohlcv_atomic(RAW_KR_DIR / f"{code}.parquet", norm)
                else:
                    alt = "KQ" if kr_boards.get(code, "KS") == "KS" else "KS"
                    fallback.append((code, alt))
        except Exception as exc:
            logger.warning("KR batch %d warning: %s", i, exc)

    if fallback:
        for i in range(0, len(fallback), batch_size):
            f_chunk = fallback[i : i + batch_size]
            alt_map = {f"{c}.{alt}": c for c, alt in f_chunk}
            try:
                raw_alt = yf.download(
                    tickers=list(alt_map.keys()),
                    start=start_str,
                    end=end_str,
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
                single = len(alt_map) == 1
                for yf_sym, code in alt_map.items():
                    norm = normalize_ohlcv_df(_extract_ticker_df_from_batch(raw_alt, yf_sym, single_mode=single))
                    if not norm.empty and len(norm) >= 60:
                        save_ohlcv_atomic(RAW_KR_DIR / f"{code}.parquet", norm)
            except Exception as exc:
                logger.warning("KR fallback batch %d warning: %s", i, exc)


def ensure_us_and_indices_cached(
    us_map: dict[str, str],
    *,
    start_str: str,
    end_str: str,
    min_cached_bars: int = 120,
    batch_size: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    RAW_US_DIR.mkdir(parents=True, exist_ok=True)
    RAW_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    spy_df = pd.DataFrame()
    kospi_df = pd.DataFrame()
    try:
        raw_idx = yf.download(
            tickers=["SPY", "^KS11"],
            start=start_str,
            end=end_str,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        spy_df = normalize_ohlcv_df(_extract_ticker_df_from_batch(raw_idx, "SPY", single_mode=False))
        kospi_df = normalize_ohlcv_df(_extract_ticker_df_from_batch(raw_idx, "^KS11", single_mode=False))
        if not spy_df.empty:
            save_ohlcv_atomic(RAW_INDEX_DIR / "SPY.parquet", spy_df)
        if not kospi_df.empty:
            save_ohlcv_atomic(RAW_INDEX_DIR / "KOSPI.parquet", kospi_df)
    except Exception as exc:
        logger.warning("Benchmark index download warning: %s", exc)

    missing_us: list[str] = []
    for s in us_map:
        df = load_cached_ohlcv(RAW_US_DIR / f"{s}.parquet")
        if df is None or len(df) < min_cached_bars:
            missing_us.append(s)

    logger.info("Downloading 12Y adjusted OHLCV for %d uncached US tickers (batch=%d)...", len(missing_us), batch_size)
    for i in range(0, len(missing_us), batch_size):
        chunk = missing_us[i : i + batch_size]
        try:
            raw_u = yf.download(
                tickers=chunk,
                start=start_str,
                end=end_str,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            single = len(chunk) == 1
            for sym in chunk:
                norm = normalize_ohlcv_df(_extract_ticker_df_from_batch(raw_u, sym, single_mode=single))
                if not norm.empty and len(norm) >= 60:
                    save_ohlcv_atomic(RAW_US_DIR / f"{sym}.parquet", norm)
        except Exception as exc:
            logger.warning("US batch %d warning: %s", i, exc)

    return kospi_df, spy_df


def _process_one_ticker_inproc(
    mkt: str,
    tkr: str,
    nm: str,
    pq_path: Path,
    reg_df: pd.DataFrame,
    cfg: PipelineConfig,
    cutoff_date: str,
) -> Any:
    df = load_cached_ohlcv(pq_path)
    if df is None or df.empty or len(df) < 60:
        return None

    snaps_one = extract_ticker_snapshots(
        df, market=mkt, ticker=tkr, name=nm, regime_df=reg_df, cfg=cfg, min_date=cutoff_date
    )
    snap_cnt = int(len(snaps_one))
    cat_entry = {
        "market": mkt,
        "ticker": tkr,
        "name": nm,
        "min_date": str(df["date"].iloc[0]),
        "latest_date": str(df["date"].iloc[-1]),
        "total_bars": int(len(df)),
        "snapshot_count": snap_cnt,
    }
    if snap_cnt == 0:
        return (cat_entry, None, None, None, None)

    p_i8 = quantize_zscore_i8(np.vstack(snaps_one["price_zscore_60d"].to_numpy()).astype(np.float32))
    o_i8 = quantize_zscore_i8(np.vstack(snaps_one["obv_zscore_60d"].to_numpy()).astype(np.float32))

    closes = df.sort_values("date", ascending=True)["close"].to_numpy(dtype=np.float64)
    paths = np.full((snap_cnt, 60), np.nan, dtype=np.float16)
    bars = snaps_one["bars_since_listing"].to_numpy(dtype=np.int32)
    has_fut = snaps_one["has_full_future_60d"].to_numpy(dtype=bool)
    n_c = len(closes)
    for idx in range(snap_cnt):
        if has_fut[idx]:
            t = int(bars[idx]) - 1
            if 0 <= t and (t + 60) < n_c and closes[t] > 0.0:
                rel = (closes[t + 1 : t + 61] / float(closes[t]) - 1.0) * 100.0
                paths[idx] = np.clip(rel, -99.9, 60000.0).astype(np.float16)

    keep_plus = list(COMPACT_KEEP_COLS) + ["market_regime_code"]
    sub_meta = snaps_one[keep_plus].copy()
    for col in sub_meta.columns:
        if pd.api.types.is_float_dtype(sub_meta[col]):
            sub_meta[col] = sub_meta[col].astype(np.float32)
        elif col in ("bars_since_listing", "days_since_obv_breakout"):
            sub_meta[col] = sub_meta[col].astype(np.int32)
        elif col in ("ma_alignment_code", "market_regime_code"):
            sub_meta[col] = sub_meta[col].astype(np.int8)

    return (cat_entry, sub_meta, p_i8, o_i8, paths)


def encode_combined_faiss_chunked(
    meta_df: pd.DataFrame,
    price_i8: np.ndarray,
    obv_i8: np.ndarray,
    scaler_stats: dict[str, dict[str, float]],
    cfg: PipelineConfig,
    *,
    chunk_size: int = 100_000,
) -> np.ndarray:
    n = len(meta_df)
    combined_out = np.empty((n, 133), dtype=np.float32)
    w_sum = cfg.weight_price_shape + cfg.weight_position_ma + cfg.weight_obv_pattern
    wp = np.float32(np.sqrt(cfg.weight_price_shape / w_sum))
    wm = np.float32(np.sqrt(cfg.weight_position_ma / w_sum))
    wo = np.float32(np.sqrt(cfg.weight_obv_pattern / w_sum))
    half_lb = max(cfg.obv_breakout_lookback_bars / 2.0, 1.0)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sub = meta_df.iloc[start:end]
        p_curves = dequantize_zscore_i8(price_i8[start:end])
        o_curves = dequantize_zscore_i8(obv_i8[start:end])

        r5 = _transform_robust_col(sub["return_5d_pct"], scaler_stats["return_5d_pct"])[:, None] * 1.5
        r20 = _transform_robust_col(sub["return_20d_pct"], scaler_stats["return_20d_pct"])[:, None] * 1.5
        r60 = _transform_robust_col(sub["return_60d_pct"], scaler_stats["return_60d_pct"])[:, None] * 1.5
        b_price = _l2_normalize_rows(np.hstack([p_curves, r5, r20, r60]))

        pos52 = ((pd.to_numeric(sub["pos_52w_pct"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float32) - 50.0) / 50.0)[:, None]
        d20 = _transform_robust_col(sub["ma20_disparity_pct"], scaler_stats["ma20_disparity_pct"])[:, None]
        d60 = _transform_robust_col(sub["ma60_disparity_pct"], scaler_stats["ma60_disparity_pct"])[:, None]
        d120 = _transform_robust_col(sub["ma120_disparity_pct"], scaler_stats["ma120_disparity_pct"])[:, None]
        d200 = _transform_robust_col(sub["ma200_disparity_pct"], scaler_stats["ma200_disparity_pct"])[:, None]
        d520 = _transform_robust_col(sub["ma520_disparity_pct"], scaler_stats["ma520_disparity_pct"])[:, None]
        align = pd.to_numeric(sub["ma_alignment_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)[:, None]
        reg = pd.to_numeric(sub["market_regime_code"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)[:, None] * 0.5
        b_pos = _l2_normalize_rows(np.hstack([pos52, d20, d60, d120, d200, d520, align, reg]))

        obv_ratio = _transform_robust_col(sub["obv_signal_ratio"], scaler_stats["obv_signal_ratio"])[:, None] * 2.0
        days_bo = ((pd.to_numeric(sub["days_since_obv_breakout"], errors="coerce").fillna(half_lb).to_numpy(dtype=np.float32) - half_lb) / half_lb)[:, None] * 2.0
        b_obv = _l2_normalize_rows(np.hstack([o_curves, obv_ratio, days_bo]))

        combined_out[start:end] = _l2_normalize_rows(np.hstack([b_price * wp, b_pos * wm, b_obv * wo]).astype(np.float32))

    return np.ascontiguousarray(combined_out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kr-limit", type=int, default=400)
    parser.add_argument("--us-base-limit", type=int, default=800)
    parser.add_argument("--us-r2k-limit", type=int, default=350)
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--warmup-years", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = PipelineConfig(history_years=args.years + args.warmup_years)

    kospi_n = int(round(args.kr_limit * 0.58))
    kosdaq_n = max(1, args.kr_limit - kospi_n)
    kr_raw, kr_boards = fetch_kr_universe_with_board(kospi_limit=kospi_n, kosdaq_limit=kosdaq_n)
    kr_map = dict(list(kr_raw.items())[: args.kr_limit])
    us_base = dict(list(fetch_us_universe_live(target_count=args.us_base_limit).items())[: args.us_base_limit])
    r2k_pool = fetch_russell_2000_candidates(set(us_base.keys()), pool_target=max(750, args.us_r2k_limit * 2))
    us_r2k = select_top_liquid_russell_tickers(r2k_pool, pick_count=args.us_r2k_limit)
    us_map: dict[str, str] = {**us_base, **us_r2k}

    logger.info("Universe ready: KR=%d, US=%d (Base=%d + R2K=%d) -> Total=%d.", len(kr_map), len(us_map), len(us_base), len(us_r2k), len(kr_map) + len(us_map))

    end_str = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    start_str = (date.today() - timedelta(days=int((args.years + args.warmup_years) * 365.25) + 45)).strftime("%Y-%m-%d")

    ensure_kr_ohlcv_cached(kr_map, kr_boards, start_str=start_str, end_str=end_str)
    kospi_df, spy_df = ensure_us_and_indices_cached(us_map, start_str=start_str, end_str=end_str)

    if kospi_df.empty:
        kospi_df = load_cached_ohlcv(RAW_INDEX_DIR / "KOSPI.parquet") or pd.DataFrame()
    if spy_df.empty:
        spy_df = load_cached_ohlcv(RAW_INDEX_DIR / "SPY.parquet") or pd.DataFrame()

    kr_cached_cnt = len(list(RAW_KR_DIR.glob("*.parquet")))
    us_cached_cnt = len(list(RAW_US_DIR.glob("*.parquet")))
    logger.info("OHLCV cache summary: KR=%d files, US=%d files.", kr_cached_cnt, us_cached_cnt)

    kospi_regime = build_market_regime_table(kospi_df, short_ma=20, long_ma=60, benchmark_name="KOSPI")
    spy_regime = build_market_regime_table(spy_df, short_ma=20, long_ma=60, benchmark_name="SPY")

    cutoff_date = (date.today() - timedelta(days=int(args.years * 365.25))).strftime("%Y-%m-%d")
    specs = [
        ("KR", c, nm, RAW_KR_DIR / f"{c}.parquet", kospi_regime) for c, nm in sorted(kr_map.items())
    ] + [
        ("US", s, nm, RAW_US_DIR / f"{s}.parquet", spy_regime) for s, nm in sorted(us_map.items())
    ]

    logger.info("Extracting 10Y EMA snapshots across %d stocks in-process (searchsorted vectorized)...", len(specs))
    scalar_frames: list[pd.DataFrame] = []
    price_i8_chunks: list[np.ndarray] = []
    obv_i8_chunks: list[np.ndarray] = []
    fwd_f16_chunks: list[np.ndarray] = []
    catalog_items: list[dict[str, Any]] = []

    for idx_i, (mkt, tkr, nm, pq_path, reg_df) in enumerate(specs, start=1):
        res = _process_one_ticker_inproc(mkt, tkr, nm, pq_path, reg_df, cfg, cutoff_date)
        if res is None:
            continue
        cat_entry, sub_meta, p_i8, o_i8, paths = res
        catalog_items.append(cat_entry)
        if sub_meta is not None:
            scalar_frames.append(sub_meta)
            price_i8_chunks.append(p_i8)
            obv_i8_chunks.append(o_i8)
            fwd_f16_chunks.append(paths)
        if idx_i % 300 == 0:
            logger.info("Extracted %d / %d stocks...", idx_i, len(specs))

    if not scalar_frames:
        raise RuntimeError(f"0 snapshots extracted! (KR cached={kr_cached_cnt}, US cached={us_cached_cnt})")

    meta_df = pd.concat(scalar_frames, ignore_index=True)
    del scalar_frames
    price_i8 = np.vstack(price_i8_chunks)
    del price_i8_chunks
    obv_i8 = np.vstack(obv_i8_chunks)
    del obv_i8_chunks
    fwd_f16 = np.vstack(fwd_f16_chunks)
    del fwd_f16_chunks
    gc.collect()

    order = np.lexsort((meta_df["ticker"].astype(str).to_numpy(), meta_df["market"].astype(str).to_numpy(), meta_df["date"].astype(str).to_numpy()))
    meta_df = meta_df.iloc[order].reset_index(drop=True)
    price_i8 = np.ascontiguousarray(price_i8[order])
    obv_i8 = np.ascontiguousarray(obv_i8[order])
    fwd_f16 = np.ascontiguousarray(fwd_f16[order])
    del order
    gc.collect()

    n_total = len(meta_df)
    logger.info("Snapshots extracted: %d across %d tickers (regimes: %s).", n_total, len(catalog_items), meta_df["market_regime"].value_counts().to_dict())

    COMPACT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(COMPACT_DIR / "price_z60_i8.npy", price_i8)
    np.save(COMPACT_DIR / "obv_z60_i8.npy", obv_i8)
    np.save(COMPACT_DIR / "fwd_paths_f16.npy", fwd_f16)
    del fwd_f16
    gc.collect()

    scaler_stats = _fit_robust_stats(meta_df, ROBUST_SCALAR_COLS)
    combined_mat = encode_combined_faiss_chunked(meta_df, price_i8, obv_i8, scaler_stats, cfg)
    del price_i8, obv_i8
    gc.collect()

    faiss_idx, idx_info = _build_adaptive_combined_index(combined_mat, index_mode="ivf_sq8")
    faiss.write_index(faiss_idx, str(COMPACT_DIR / "combined.index"))
    del combined_mat, faiss_idx
    gc.collect()

    faiss_meta = {
        "total_vectors": int(n_total),
        "combined_dim": 133,
        "price_shape_dim": 60,
        "obv_shape_dim": 60,
        "metric": "InnerProduct_UnitNorm_Cosine",
        "index_type": idx_info["index_type"],
        "nlist": idx_info["nlist"],
        "nprobe": idx_info["nprobe"],
        "weights": {
            "price_shape": cfg.weight_price_shape,
            "position_ma": cfg.weight_position_ma,
            "obv_pattern": cfg.weight_obv_pattern,
        },
        "scaler_stats": scaler_stats,
    }
    (COMPACT_DIR / "index_meta.json").write_text(json.dumps(faiss_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    date_min_s, date_max_s = str(meta_df["date"].min()), str(meta_df["date"].max())
    meta_df = meta_df[list(COMPACT_KEEP_COLS)].copy()
    for col in COMPACT_CATEGORY_COLS:
        if col in meta_df.columns:
            meta_df[col] = meta_df[col].astype("category")
    meta_df.to_parquet(COMPACT_DIR / "meta.parquet", index=False, compression="zstd")
    del meta_df
    gc.collect()

    catalog_items.sort(key=lambda x: (x["market"], x["ticker"]))
    (COMPACT_DIR / "tickers_catalog.json").write_text(json.dumps(catalog_items, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    version_sig = hashlib.sha256(f"{now_iso}:{n_total}:{len(catalog_items)}:{date_max_s}".encode("utf-8")).hexdigest()[:10]
    file_sizes = {f: (COMPACT_DIR / f).stat().st_size for f in COMPACT_REQUIRED_FILES if f != "bundle_manifest.json" and (COMPACT_DIR / f).exists()}
    manifest = {
        "format_version": 2,
        "version": f"{datetime.now(timezone.utc).strftime('%Y%m%d')}-{version_sig}",
        "created_at": now_iso,
        "universe_preset": "kr400_us1150_r2k",
        "history_years": int(args.years),
        "total_snapshots": int(n_total),
        "total_tickers": int(len(catalog_items)),
        "kr_tickers": sum(1 for c in catalog_items if c["market"] == "KR"),
        "us_tickers": sum(1 for c in catalog_items if c["market"] == "US"),
        "us_russell2000_added": int(len(us_r2k)),
        "date_min": date_min_s,
        "date_max": date_max_s,
        "faiss_index_type": idx_info["index_type"],
        "faiss_nlist": idx_info["nlist"],
        "faiss_nprobe": idx_info["nprobe"],
        "uncompressed_bytes": int(sum(file_sizes.values())),
        "files": file_sizes,
    }
    (COMPACT_DIR / "bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    final_manifest = pack_compact_bundle(compact_dir=COMPACT_DIR, bundle_path=COMPACT_BUNDLE_PATH, manifest_path=COMPACT_MANIFEST_PATH)
    logger.info(
        "DONE in %.1fs! %d tickers, %d snapshots -> bundle=%.2f MB (meta.parquet=%.2f MB).",
        time.perf_counter() - t0,
        final_manifest["total_tickers"],
        final_manifest["total_snapshots"],
        final_manifest["bundle_bytes"] / (1024 * 1024),
        final_manifest["files"]["meta.parquet"] / (1024 * 1024),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
