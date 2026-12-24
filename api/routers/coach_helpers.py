"""Small shared helper for Lab router."""

from __future__ import annotations


def format_lab_clock(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}" if sec < 60 else f"{m}:{int(round(s)):02d}"
