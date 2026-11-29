from __future__ import annotations

import math
from typing import Any

from .generator.baseline import BASELINE_SPECS
from .generator.config import ForecastConfig, GeneratorConfig
from .generator.noise import NOISE_SPECS
from .generator.sampler import sample_count
from .processor.pipeline import resolve_horizon

MIN_SAMPLES = 20
MIN_TRAIN = 8
MAX_SAMPLES = 20000


class ConfigError(Exception):
    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field
        self.message = message

    def __str__(self) -> str:
        return self.message


def _require(condition: bool, field: str, message: str) -> None:
    if not condition:
        raise ConfigError(field, message)


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def validate_generator(cfg: GeneratorConfig) -> None:
    _require(_finite(cfg.sample_rate) and 0 < cfg.sample_rate <= 1000, "sample_rate", "采样率需在 0 到 1000 Hz 之间")
    _require(_finite(cfg.duration) and 0 < cfg.duration, "duration", "时长必须大于 0")
    _require(_finite(cfg.start_time), "start_time", "起始时间必须是有限数值")

    count = sample_count(cfg)
    _require(count >= 50, "duration", f"样本数至少 50 个，当前为 {count} 个")
    _require(count <= 20000, "duration", f"样本数不能超过 20000 个，当前为 {count} 个")

    for index, component in enumerate(cfg.components):
        field = f"components[{index}].type"
        _require(component.type in BASELINE_SPECS, field, f"未知的基准曲线类型: {component.type}")
        _require(_finite(component.weight), f"components[{index}].weight", "权重必须是有限数值")
        params = component.params
        if component.type == "sine":
            _require(abs(float(params.get("period", 100.0))) > 1e-9, f"components[{index}].params.period", "周期不能为 0")
        if component.type == "gaussian_bump":
            _require(float(params.get("width", 1.0)) > 0, f"components[{index}].params.width", "宽度必须大于 0")
        if component.type == "piecewise_linear":
            points = params.get("points") or []
            _require(len(points) >= 2, f"components[{index}].params.points", "分段线性至少需要 2 个控制点")

    noise = cfg.noise
    _require(noise.type in NOISE_SPECS, "noise.type", f"未知的噪声类型: {noise.type}")
    low, high = noise.variance_range
    _require(_finite(low) and low >= 0, "noise.variance_range", "噪声标准差下限不能为负")
    _require(_finite(high) and high >= 0, "noise.variance_range", "噪声标准差上限不能为负")
    _require(low <= high, "noise.variance_range", "噪声标准差下限不能大于上限")
    _require(noise.variance_mode in {"piecewise", "linear"}, "noise.variance_mode", "方差模式只支持 piecewise 或 linear")
    _require(1 <= noise.segments <= 50, "noise.segments", "分段数需在 1 到 50 之间")

    disturbance = cfg.disturbance
    _require(0 <= disturbance.missing_rate <= 1, "disturbance.missing_rate", "缺失比例需在 0 到 1 之间")
    _require(0 <= disturbance.outlier_rate <= 1, "disturbance.outlier_rate", "异常点比例需在 0 到 1 之间")
    _require(0 <= disturbance.outlier_scale <= 100, "disturbance.outlier_scale", "异常点倍数需在 0 到 100 之间")
    _require(disturbance.quantization >= 0, "disturbance.quantization", "量化步长不能为负")


def validate_forecast(generator: GeneratorConfig, cfg: ForecastConfig) -> None:
    validate_forecast_count(sample_count(generator), cfg)


def validate_forecast_count(count: int, cfg: ForecastConfig) -> None:
    _require(MIN_SAMPLES <= count <= MAX_SAMPLES, "count", f"样本数需在 {MIN_SAMPLES} 到 {MAX_SAMPLES} 之间，当前为 {count} 个")
    _require(0.05 <= cfg.test_ratio <= 0.5, "test_ratio", "测试集比例需在 0.05 到 0.5 之间")

    arima = cfg.arima
    for name in ("p", "d", "q"):
        _require(0 <= getattr(arima, name) <= 5, f"arima.{name}", f"{name} 需在 0 到 5 之间")
    for name in ("p_max", "d_max", "q_max"):
        _require(0 <= getattr(arima, name) <= 5, f"arima.{name}", f"{name} 需在 0 到 5 之间")

    lstm = cfg.lstm
    _require(2 <= lstm.lookback <= 200, "lstm.lookback", "滑动窗口需在 2 到 200 之间")
    _require(4 <= lstm.hidden_size <= 512, "lstm.hidden_size", "隐层维度需在 4 到 512 之间")
    _require(1 <= lstm.num_layers <= 4, "lstm.num_layers", "层数需在 1 到 4 之间")
    _require(0 <= lstm.dropout <= 0.9, "lstm.dropout", "dropout 需在 0 到 0.9 之间")
    _require(1 <= lstm.epochs <= 1000, "lstm.epochs", "训练轮数需在 1 到 1000 之间")
    _require(1 <= lstm.batch_size <= 512, "lstm.batch_size", "批大小需在 1 到 512 之间")
    _require(0.0001 <= lstm.lr <= 1.0, "lstm.lr", "学习率需在 0.0001 到 1 之间")
    _require(1 <= lstm.patience <= 100, "lstm.patience", "提前停止容忍轮数需在 1 到 100 之间")
    _require(0.5 <= lstm.train_ratio <= 0.95, "lstm.train_ratio", "训练比例需在 0.5 到 0.95 之间")

    if cfg.horizon is not None:
        _require(cfg.horizon >= 2, "horizon", "预测步数至少为 2")
    _require(0 <= cfg.extra_horizon <= 2000, "extra_horizon", "纯预测步数需在 0 到 2000 之间")

    horizon = min(resolve_horizon(cfg, count), max(2, count - MIN_TRAIN))
    split = count - horizon
    _require(split >= MIN_TRAIN, "horizon", f"训练段过短：总样本 {count}，预测步数 {horizon}")


def default_payload() -> dict[str, Any]:
    generator = GeneratorConfig()
    forecast = ForecastConfig()
    return {
        "generator": generator.to_dict(),
        "forecast": forecast.to_dict(),
        "specs": {
            "baseline": BASELINE_SPECS,
            "noise": NOISE_SPECS,
        },
    }
