"""yfinance batch DataFrame extractor."""

from __future__ import annotations

import pandas as pd


def _extract_ticker_df_from_batch(batch_df: pd.DataFrame, ticker: str, single_mode: bool) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = set(batch_df.columns.get_level_values(0))
        lvl1 = set(batch_df.columns.get_level_values(1))
        if ticker in lvl0:
            sub = batch_df[ticker].copy()
        elif ticker in lvl1:
            sub = batch_df.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    elif single_mode:
        sub = batch_df.copy()
    else:
        return pd.DataFrame()

    sub = sub.dropna(how="all")
    if sub.empty:
        return pd.DataFrame()
    return sub.reset_index()
