from __future__ import annotations

import numpy as np


def harmonic_design(t, period: float) -> np.ndarray:
    """线性趋势 + 基频与二次谐波的 sin/cos 设计矩阵。"""
    t = np.asarray(t, dtype=float)
    angle = 2.0 * np.pi * t / float(period)
    return np.column_stack(
        [
            np.ones_like(t),
            t,
            np.sin(angle),
            np.cos(angle),
            np.sin(2.0 * angle),
            np.cos(2.0 * angle),
        ]
    )


def fit_harmonics(values, period: float) -> np.ndarray:
    """最小二乘拟合趋势与季节分量，返回设计矩阵系数。"""
    t = np.arange(len(values), dtype=float)
    design = harmonic_design(t, period)
    coef, *_ = np.linalg.lstsq(design, np.asarray(values, dtype=float), rcond=None)
    return coef


def _residual_sse(values: np.ndarray, period: float) -> float:
    t = np.arange(len(values), dtype=float)
    coef = fit_harmonics(values, period)
    resid = values - harmonic_design(t, period) @ coef
    return float(resid @ resid)


def _refine_period(values: np.ndarray, coarse: float, min_period: int, min_cycles: int) -> float | None:
    """在 FFT 粗定位附近用谐波拟合残差搜索小数周期。"""
    n = len(values)
    low = max(float(min_period), coarse * 0.7)
    high = min(coarse * 1.3, n / float(min_cycles))
    if high <= low:
        return None

    best = coarse
    best_sse = float("inf")
    grid = np.linspace(low, high, 81)
    for candidate in grid:
        sse = _residual_sse(values, float(candidate))
        if sse < best_sse:
            best_sse = sse
            best = float(candidate)

    span = 2.0 * (high - low) / (len(grid) - 1)
    fine = np.linspace(max(low, best - span), min(high, best + span), 61)
    for candidate in fine:
        sse = _residual_sse(values, float(candidate))
        if sse < best_sse:
            best_sse = sse
            best = float(candidate)
    return best


def detect_period(
    values,
    min_period: int = 4,
    min_cycles: int = 2,
    min_peak_ratio: float = 4.0,
) -> float | None:
    """用去趋势频谱粗定位主周期，再用谐波拟合细化到小数周期。"""
    x = np.asarray(values, dtype=float)
    n = len(x)
    max_period = n / float(max(2, min_cycles))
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

    search = spectrum.copy()
    search[0] = 0.0
    dominant = periods[int(np.argmax(search))]
    if dominant > max_period:
        # 主周期长于当前数据能支撑的周期数，不把低频泄漏当成更短的周期
        return None

    mask = (periods >= min_period) & (periods <= max_period)
    if not mask.any():
        return None

    masked = np.where(mask, spectrum, 0.0)
    peak = float(masked.max())
    baseline = float(np.median(spectrum[1:])) if len(spectrum) > 1 else 0.0
    if baseline <= 0 or peak / baseline < min_peak_ratio:
        return None

    coarse = float(periods[int(np.argmax(masked))])
    refined = _refine_period(resid, coarse, min_period, min_cycles)
    if refined is None or refined < min_period or n / refined < min_cycles:
        return None
    return round(refined, 2)
