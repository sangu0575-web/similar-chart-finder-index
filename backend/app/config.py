"""Central configuration for the Similar Chart Finder index builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = BACKEND_DIR / "data"
RAW_OHLCV_DIR = DATA_DIR / "raw_ohlcv"
RAW_KR_DIR = RAW_OHLCV_DIR / "kr"
RAW_US_DIR = RAW_OHLCV_DIR / "us"
RAW_INDEX_DIR = RAW_OHLCV_DIR / "index"

SNAPSHOT_DIR = DATA_DIR / "snapshots"
SNAPSHOT_PARQUET_PATH = SNAPSHOT_DIR / "snapshots.parquet"
SNAPSHOT_SQLITE_PATH = SNAPSHOT_DIR / "snapshots.sqlite"

FAISS_DIR = DATA_DIR / "faiss"
FAISS_COMBINED_INDEX_PATH = FAISS_DIR / "combined.index"
FAISS_PRICE_INDEX_PATH = FAISS_DIR / "price_shape.index"
FAISS_OBV_INDEX_PATH = FAISS_DIR / "obv_shape.index"
FAISS_META_PATH = FAISS_DIR / "index_meta.json"

COMPACT_DIR = DATA_DIR / "compact"
COMPACT_BUNDLE_PATH = DATA_DIR / "index_bundle.tar.gz"
COMPACT_MANIFEST_PATH = DATA_DIR / "bundle_manifest.json"
DEFAULT_GITHUB_INDEX_REPO = "sangu0575-web/similar-chart-finder-index"
DEFAULT_GITHUB_INDEX_TAG = "latest-index"

DEFAULT_KR_TICKERS: dict[str, str] = {
    "005930": "삼성전자",
    "000660": "SK하이닉스",
    "373220": "LG에너지솔루션",
    "207940": "삼성바이오로직스",
    "005380": "현대차",
    "000270": "기아",
    "068270": "셀트리온",
    "035420": "NAVER",
    "035720": "카카오",
    "105560": "KB금융",
    "005490": "POSCO홀딩스",
    "012450": "한화에어로스페이스",
    "042660": "한화오션",
    "247540": "에코프로비엠",
    "196170": "알테오젠",
}

DEFAULT_US_TICKERS: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "AMD": "Advanced Micro Devices",
    "NFLX": "Netflix",
    "COST": "Costco",
    "JPM": "JPMorgan Chase",
    "LLY": "Eli Lilly",
    "PLTR": "Palantir Technologies",
    "ARM": "Arm Holdings",
}


@dataclass(frozen=True)
class PipelineConfig:
    history_years: int = 10
    kr_request_sleep_sec: float = 0.3
    us_batch_size: int = 50
    incremental_overlap_days: int = 10
    adjustment_rel_tol: float = 1e-3
    obv_period: int = 70
    obv_signal_period: int = 20
    obv_mode: str = "rolling"
    obv_breakout_lookback_bars: int = 20
    tv_ma_period: int = 20
    tv_trend_lag_bars: int = 5
    shape_window_bars: int = 60
    pos_52w_bars: int = 250
    ma_periods: tuple[int, ...] = (20, 60, 120, 200, 520)
    index_ma_periods: tuple[int, int] = (20, 60)
    future_horizons: tuple[int, ...] = (5, 20, 60)
    weight_price_shape: float = 0.45
    weight_position_ma: float = 0.30
    weight_obv_pattern: float = 0.25
