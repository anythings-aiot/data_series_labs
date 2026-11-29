from __future__ import annotations

import numpy as np

from .baseline import evaluate
from .config import GeneratorConfig
from .noise import generate_noise


def sample_count(cfg: GeneratorConfig) -> int:
    return int(np.floor(cfg.duration * cfg.sample_rate)) + 1


def build_time_axis(cfg: GeneratorConfig) -> tuple[np.ndarray, float]:
    dt = 1.0 / cfg.sample_rate
    n = sample_count(cfg)
    t = cfg.start_time + np.arange(n, dtype=float) * dt
    return t, dt


def _to_list(values: np.ndarray, digits: int = 6) -> list[float | None]:
    return [round(float(v), digits) if np.isfinite(v) else None for v in values]


def generate_series(cfg: GeneratorConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    t, dt = build_time_axis(cfg)
    baseline = evaluate(t, cfg.components)
    noise = generate_noise(t, cfg.noise, rng)
    y = baseline + noise

    disturbance = cfg.disturbance
    sigma_ref = float(np.std(noise)) if len(noise) else 0.0
    if not np.isfinite(sigma_ref) or sigma_ref <= 0.0:
        sigma_ref = 1.0

    if disturbance.outlier_rate > 0.0:
        count = int(round(len(y) * disturbance.outlier_rate))
        if count > 0:
            indices = rng.choice(len(y), size=min(count, len(y)), replace=False)
            y[indices] = y[indices] + rng.normal(0.0, 1.0, len(indices)) * disturbance.outlier_scale * sigma_ref

    if disturbance.missing_rate > 0.0:
        mask = rng.random(len(y)) < disturbance.missing_rate
        y[mask] = np.nan

    if disturbance.quantization > 0.0:
        y = np.round(y / disturbance.quantization) * disturbance.quantization

    return {
        "meta": {
            "sample_rate": cfg.sample_rate,
            "dt": dt,
            "duration": cfg.duration,
            "start_time": cfg.start_time,
            "count": len(t),
            "seed": cfg.seed,
        },
        "t": _to_list(t),
        "baseline": _to_list(baseline),
        "noise": _to_list(noise),
        "y": _to_list(y),
    }
