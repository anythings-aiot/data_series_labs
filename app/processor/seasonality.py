from __future__ import annotations

import numpy as np


def detect_period(
    values,
    min_period: int = 4,
    min_cycles: int = 3,
    min_peak_ratio: float = 4.0,
) -> int | None:
    """用去趋势后的频谱峰值检测主周期，置信度不足时返回 None。"""
    x = np.asarray(values, dtype=float)
    n = len(x)
    max_period = n // max(2, min_cycles)
    if n < max(8, min_period * min_cycles) or max_period < min_period:
        return None

    t = np.arange(n, dtype=float)
    coef = np.polyfit(t, x, 1)
    resid = x - np.polyval(coef, t)
    if not np.isfinite(resid).all() or float(np.std(resid)) < 1e-9:
        return None

    spectrum = np.abs(np.fft.rfft(resid))
    freqs = np.fft.rfftfreq(n)
    periods = np.divide(1.0, freqs, out=np.full_like(freqs, np.inf), where=freqs > 0)
    mask = (periods >= min_period) & (periods <= max_period)
    if not mask.any():
        return None

    masked = np.where(mask, spectrum, 0.0)
    peak = float(masked.max())
    baseline = float(np.median(spectrum[1:])) if len(spectrum) > 1 else 0.0
    if baseline <= 0 or peak / baseline < min_peak_ratio:
        return None

    period = int(round(float(periods[int(np.argmax(masked))])))
    if period < min_period or n / period < min_cycles:
        return None
    return period
