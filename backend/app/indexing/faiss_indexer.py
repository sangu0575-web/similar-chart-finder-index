"""FAISS IVF-SQ8 / Flat vector indexer helpers."""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np
import pandas as pd

ROBUST_SCALAR_COLS = [
    "return_5d_pct",
    "return_20d_pct",
    "return_60d_pct",
    "ma20_disparity_pct",
    "ma60_disparity_pct",
    "ma120_disparity_pct",
    "ma200_disparity_pct",
    "ma520_disparity_pct",
    "obv_signal_ratio",
]


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / safe_norms).astype(np.float32)


def _fit_robust_stats(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for col in cols:
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            stats[col] = {"median": 0.0, "iqr": 1.0}
            continue
        med = float(np.median(vals))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        iqr = float(q75 - q25)
        if not np.isfinite(iqr) or iqr < 1e-6:
            std = float(np.std(vals, ddof=0))
            iqr = std if std > 1e-6 else 1.0
        stats[col] = {"median": round(med, 6), "iqr": round(iqr, 6)}
    return stats


def _transform_robust_col(series: pd.Series, stat: dict[str, float], *, clip_bound: float = 4.0) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    med = float(stat["median"])
    iqr = max(float(stat["iqr"]), 1e-6)
    scaled = (arr - med) / iqr
    scaled = np.where(np.isfinite(scaled), np.clip(scaled, -clip_bound, clip_bound), 0.0)
    return scaled.astype(np.float32)


def _build_adaptive_combined_index(
    combined_mat: np.ndarray,
    *,
    index_mode: str = "ivf_sq8",
    ivf_threshold: int = 40_000,
) -> tuple[faiss.Index, dict[str, Any]]:
    n, dim = combined_mat.shape
    mode = (index_mode or "auto").strip().lower()
    use_ivf_sq8 = (mode == "ivf_sq8") or (mode == "auto" and n >= ivf_threshold)

    if use_ivf_sq8 and n >= 256:
        nlist = int(max(64, min(512, round(np.sqrt(n)))))
        nlist = max(8, min(nlist, max(8, n // 39)))
        nprobe = int(max(16, min(nlist, max(24, nlist // 6))))
        quantizer = faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFScalarQuantizer(
            quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        if n > 150_000:
            rng = np.random.default_rng(42)
            train_ids = rng.choice(n, size=150_000, replace=False)
            idx.train(np.ascontiguousarray(combined_mat[train_ids]))
        else:
            idx.train(combined_mat)
        idx.add(combined_mat)
        idx.nprobe = nprobe
        return idx, {"index_type": "IndexIVFScalarQuantizer_QT8", "nlist": nlist, "nprobe": nprobe}

    idx_flat = faiss.IndexFlatIP(dim)
    idx_flat.add(combined_mat)
    return idx_flat, {"index_type": "IndexFlatIP", "nlist": None, "nprobe": None}
