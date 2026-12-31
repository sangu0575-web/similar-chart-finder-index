"""Universe resolver for KR 400 & US 800 base equities."""

from __future__ import annotations

import html
import json
import logging
import re
from typing import Optional
import urllib.request

from app.config import DEFAULT_KR_TICKERS, DEFAULT_US_TICKERS

logger = logging.getLogger(__name__)
_USER_AGENT = "SimilarChartFinder/1.0 (quant-research-pipeline; contact@similar-chart-finder.local)"

_KR_EXCLUDE_NAME_RE = re.compile(
    r"(스팩|SPAC|리츠|REIT|인버스|레버리지|KODEX|TIGER|KBSTAR|ACE|SOL|RISE|HANARO|KOSEF|ARIRANG|TIMEFOLIO|ETN|선물|채권|머니마켓|CD금리|KOFR|우B$|우C$|\d우B?$|\(전환\)|우$)",
    flags=re.IGNORECASE,
)


def _http_get_bytes(url: str, *, timeout: int = 15, extra_headers: Optional[dict[str, str]] = None) -> bytes:
    headers = {"User-Agent": _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_kr_universe_with_board(
    *,
    kospi_limit: int = 232,
    kosdaq_limit: int = 168,
    max_pages_per_market: int = 14,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (kr_name_map, kr_board_map) where board is 'KS' or 'KQ'."""
    selected: dict[str, str] = dict(DEFAULT_KR_TICKERS)
    boards: dict[str, str] = {c: ("KQ" if c in ("247540", "196170") else "KS") for c in DEFAULT_KR_TICKERS}

    for market_code, suffix, target_cnt in (("KOSPI", "KS", kospi_limit), ("KOSDAQ", "KQ", kosdaq_limit)):
        added = 0
        for page in range(1, max_pages_per_market + 1):
            if added >= target_cnt:
                break
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{market_code}?page={page}&pageSize=100"
            try:
                raw = _http_get_bytes(
                    url,
                    timeout=12,
                    extra_headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
                )
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception as exc:
                logger.warning("Naver JSON universe fetch failed (market=%s, page=%d): %s", market_code, page, exc)
                break

            stocks = payload.get("stocks") or []
            if not stocks:
                break

            for row in stocks:
                code = str(row.get("itemCode", "")).strip()
                name = html.unescape(str(row.get("stockName", "")).strip())
                if not re.fullmatch(r"\d{6}", code):
                    continue
                if not name or _KR_EXCLUDE_NAME_RE.search(name):
                    continue
                if code not in selected:
                    selected[code] = name
                boards[code] = suffix
                added += 1
                if added >= target_cnt:
                    break

    return selected, boards


def fetch_us_universe_live(*, target_count: int = 800) -> dict[str, str]:
    selected: dict[str, str] = dict(DEFAULT_US_TICKERS)
    try:
        raw = _http_get_bytes(
            "https://www.sec.gov/files/company_tickers.json",
            timeout=15,
            extra_headers={"Accept": "application/json"},
        )
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        for entry in payload.values():
            if len(selected) >= target_count:
                break
            ticker = str(entry.get("ticker", "")).strip().upper()
            title = str(entry.get("title", "")).strip()
            if not re.fullmatch(r"[A-Z]{1,5}", ticker):
                continue
            if len(ticker) == 5 and ticker.endswith(("W", "U", "R", "Y", "F", "Q")):
                continue
            if ticker not in selected:
                selected[ticker] = title.title() if title.isupper() else title
    except Exception as exc:
        logger.warning("SEC US ticker catalog fetch failed: %s", exc)
    return selected
