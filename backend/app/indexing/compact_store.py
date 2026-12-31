"""Compact store quantization & bundle packing utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any

import numpy as np

from app.config import COMPACT_BUNDLE_PATH, COMPACT_DIR, COMPACT_MANIFEST_PATH

ZSCORE_CLIP = 4.0
ZSCORE_I8_SCALE = 127.0 / ZSCORE_CLIP

COMPACT_REQUIRED_FILES = (
    "meta.parquet",
    "price_z60_i8.npy",
    "obv_z60_i8.npy",
    "fwd_paths_f16.npy",
    "combined.index",
    "index_meta.json",
    "tickers_catalog.json",
    "bundle_manifest.json",
)

COMPACT_KEEP_COLS = (
    "market",
    "ticker",
    "name",
    "date",
    "bars_since_listing",
    "close",
    "return_5d_pct",
    "return_20d_pct",
    "return_60d_pct",
    "pos_52w_pct",
    "ma20_disparity_pct",
    "ma60_disparity_pct",
    "ma120_disparity_pct",
    "ma200_disparity_pct",
    "ma520_disparity_pct",
    "has_ma520",
    "ma_alignment_code",
    "ma_alignment_label",
    "ma_alignment_score",
    "obv_signal_ratio",
    "days_since_obv_breakout",
    "market_regime",
    "has_full_future_60d",
    "fwd_ret_5d_pct",
    "fwd_mfe_5d_pct",
    "fwd_mae_5d_pct",
    "fwd_ret_20d_pct",
    "fwd_mfe_20d_pct",
    "fwd_mae_20d_pct",
    "fwd_ret_60d_pct",
    "fwd_mfe_60d_pct",
    "fwd_mae_60d_pct",
)
COMPACT_CATEGORY_COLS = ("market", "ticker", "name", "date", "ma_alignment_label", "market_regime")


def quantize_zscore_i8(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.nan_to_num(arr, nan=0.0), -ZSCORE_CLIP, ZSCORE_CLIP)
    return np.rint(clipped * ZSCORE_I8_SCALE).astype(np.int8)


def dequantize_zscore_i8(arr_i8: np.ndarray) -> np.ndarray:
    return (np.asarray(arr_i8, dtype=np.float32) * np.float32(1.0 / ZSCORE_I8_SCALE))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_compact_bundle(
    compact_dir: Path = COMPACT_DIR,
    bundle_path: Path = COMPACT_BUNDLE_PATH,
    manifest_path: Path = COMPACT_MANIFEST_PATH,
) -> dict[str, Any]:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = bundle_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        for fname in COMPACT_REQUIRED_FILES:
            tf.add(compact_dir / fname, arcname=fname)
    tmp_tar.replace(bundle_path)

    manifest = json.loads((compact_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    manifest["bundle_bytes"] = int(bundle_path.stat().st_size)
    manifest["bundle_sha256"] = _sha256_file(bundle_path)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    (compact_dir / "bundle_manifest.json").write_text(manifest_text, encoding="utf-8")
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return manifest
