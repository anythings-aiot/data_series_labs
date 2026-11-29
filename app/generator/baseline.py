from __future__ import annotations

import numpy as np

from .config import ComponentConfig

BASELINE_SPECS: dict[str, dict] = {
    "constant": {
        "label": "常数",
        "params": [{"key": "level", "label": "水平", "default": 0.0, "step": 1.0}],
    },
    "linear": {
        "label": "线性趋势",
        "params": [
            {"key": "slope", "label": "斜率", "default": 0.0, "step": 0.01},
            {"key": "intercept", "label": "截距", "default": 0.0, "step": 1.0},
        ],
    },
    "sine": {
        "label": "正弦",
        "params": [
            {"key": "amplitude", "label": "振幅", "default": 1.0, "step": 0.5},
            {"key": "period", "label": "周期(秒)", "default": 100.0, "step": 5.0},
            {"key": "phase", "label": "相位", "default": 0.0, "step": 0.1},
        ],
    },
    "step": {
        "label": "阶跃",
        "params": [
            {"key": "at", "label": "发生时间(秒)", "default": 300.0, "step": 10.0},
            {"key": "height", "label": "阶跃量", "default": 5.0, "step": 1.0},
        ],
    },
    "gaussian_bump": {
        "label": "高斯脉冲",
        "params": [
            {"key": "center", "label": "中心(秒)", "default": 300.0, "step": 10.0},
            {"key": "width", "label": "宽度", "default": 30.0, "step": 5.0},
            {"key": "height", "label": "高度", "default": 10.0, "step": 1.0},
        ],
    },
    "exp_decay": {
        "label": "指数衰减",
        "params": [
            {"key": "amplitude", "label": "初始幅度", "default": 10.0, "step": 1.0},
            {"key": "decay", "label": "衰减系数", "default": 0.01, "step": 0.001},
        ],
    },
    "piecewise_linear": {
        "label": "分段线性",
        "params": [
            {
                "key": "points",
                "label": "控制点(t:y, 逗号分隔)",
                "type": "points",
                "default": [[0.0, 0.0], [300.0, 20.0], [600.0, 10.0]],
            }
        ],
    },
}


def _constant(t: np.ndarray, params: dict) -> np.ndarray:
    return np.full_like(t, float(params.get("level", 0.0)), dtype=float)


def _linear(t: np.ndarray, params: dict) -> np.ndarray:
    return float(params.get("slope", 0.0)) * t + float(params.get("intercept", 0.0))


def _sine(t: np.ndarray, params: dict) -> np.ndarray:
    period = float(params.get("period", 100.0))
    amplitude = float(params.get("amplitude", 0.0))
    phase = float(params.get("phase", 0.0))
    if abs(period) < 1e-9:
        return np.zeros_like(t)
    return amplitude * np.sin(2.0 * np.pi * t / period + phase)


def _step(t: np.ndarray, params: dict) -> np.ndarray:
    at = float(params.get("at", 0.0))
    height = float(params.get("height", 0.0))
    return np.where(t >= at, height, 0.0)


def _gaussian_bump(t: np.ndarray, params: dict) -> np.ndarray:
    center = float(params.get("center", 0.0))
    width = float(params.get("width", 1.0))
    height = float(params.get("height", 0.0))
    if abs(width) < 1e-9:
        return np.zeros_like(t)
    return height * np.exp(-((t - center) ** 2) / (2.0 * width ** 2))


def _exp_decay(t: np.ndarray, params: dict) -> np.ndarray:
    amplitude = float(params.get("amplitude", 0.0))
    decay = float(params.get("decay", 0.0))
    return amplitude * np.exp(-decay * t)


def _piecewise_linear(t: np.ndarray, params: dict) -> np.ndarray:
    points = params.get("points") or []
    pairs = []
    for item in points:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                pairs.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError):
                continue
    if len(pairs) < 2:
        return np.zeros_like(t)
    pairs.sort(key=lambda pair: pair[0])
    xs = np.array([pair[0] for pair in pairs], dtype=float)
    ys = np.array([pair[1] for pair in pairs], dtype=float)
    return np.interp(t, xs, ys)


_REGISTRY = {
    "constant": _constant,
    "linear": _linear,
    "sine": _sine,
    "step": _step,
    "gaussian_bump": _gaussian_bump,
    "exp_decay": _exp_decay,
    "piecewise_linear": _piecewise_linear,
}


def evaluate(t: np.ndarray, components: list[ComponentConfig]) -> np.ndarray:
    baseline = np.zeros_like(t, dtype=float)
    for component in components:
        fn = _REGISTRY.get(component.type)
        if fn is None:
            raise ValueError(f"未知的基准曲线类型: {component.type}")
        baseline = baseline + float(component.weight) * fn(t, component.params)
    return baseline
