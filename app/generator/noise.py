from __future__ import annotations

import numpy as np

from .config import NoiseConfig

NOISE_SPECS: dict[str, dict] = {
    "none": {"label": "无噪声", "params": []},
    "gaussian": {"label": "高斯白噪声", "params": []},
    "uniform": {"label": "均匀分布", "params": []},
    "student_t": {
        "label": "t 分布",
        "params": [{"key": "df", "label": "自由度", "default": 4.0, "step": 1.0}],
    },
    "ar1": {
        "label": "AR(1) 有色噪声",
        "params": [{"key": "phi", "label": "自相关系数", "default": 0.7, "step": 0.05}],
    },
}


def build_sigma(t: np.ndarray, noise: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    n = len(t)
    low, high = noise.variance_range
    if low > high:
        low, high = high, low
    if abs(high - low) < 1e-12:
        return np.full(n, low, dtype=float)
    if noise.variance_mode == "linear":
        return np.linspace(low, high, n)
    segments = max(1, int(noise.segments))
    chunks = np.array_split(np.arange(n), segments)
    sigmas = rng.uniform(low, high, len(chunks))
    sigma = np.empty(n, dtype=float)
    for indices, value in zip(chunks, sigmas):
        sigma[indices] = value
    return sigma


def generate_noise(t: np.ndarray, noise: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    n = len(t)
    if noise.type == "none":
        return np.zeros(n, dtype=float)
    sigma = build_sigma(t, noise, rng)
    if noise.type == "gaussian":
        return rng.normal(0.0, sigma)
    if noise.type == "uniform":
        bound = sigma * np.sqrt(3.0)
        return rng.uniform(-bound, bound)
    if noise.type == "student_t":
        df = float(noise.params.get("df", 4.0))
        if df <= 2.0:
            df = 3.0
        raw = rng.standard_t(df, n)
        scale = sigma / np.sqrt(df / (df - 2.0))
        return raw * scale
    if noise.type == "ar1":
        phi = float(noise.params.get("phi", 0.7))
        phi = min(max(phi, -0.99), 0.99)
        innovations = rng.normal(0.0, 1.0, n) * sigma * np.sqrt(1.0 - phi ** 2)
        out = np.empty(n, dtype=float)
        out[0] = innovations[0]
        for i in range(1, n):
            out[i] = phi * out[i - 1] + innovations[i]
        return out
    raise ValueError(f"未知的噪声类型: {noise.type}")
