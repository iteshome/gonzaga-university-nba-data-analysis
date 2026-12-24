"""Strict RFC-8259 JSON serialization & domain sanitization helpers."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas types, NaN/Inf, and int dict keys to JSON-safe Python values."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        return df_to_records(obj)
    if isinstance(obj, pd.Series):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def df_to_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert a DataFrame to sanitized JSON-safe list[dict] records."""
    if df is None or df.empty:
        return []
    clean = df.astype(object).where(pd.notnull(df), None)
    return [sanitize_for_json(row) for row in clean.to_dict(orient="records")]


def safe_height_label(height_inches: Any, formatter: Any) -> str:
    """Format height inches cleanly, returning '—' for null or invalid values."""
    val = sanitize_for_json(height_inches)
    if val is None:
        return "—"
    res = str(formatter(val))
    return "—" if res in ("N/A", "nan", "None", "") else res


def hydration_tier_from_score(score: float) -> str:
    """Map numeric Hydration Sponsor score (0-100) to canonical tier code."""
    if score >= 80.0:
        return "PEAK"
    if score >= 60.0:
        return "NORMAL"
    if score >= 40.0:
        return "FATIGUED"
    return "REDLINE"
