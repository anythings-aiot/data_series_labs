from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_pair(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (_as_float(value[0], default[0]), _as_float(value[1], default[1]))
    return default


@dataclass
class ComponentConfig:
    type: str = "constant"
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ComponentConfig":
        return cls(
            type=str(data.get("type", "constant")),
            weight=_as_float(data.get("weight"), 1.0),
            params=dict(data.get("params") or {}),
        )


@dataclass
class NoiseConfig:
    type: str = "gaussian"
    params: dict[str, Any] = field(default_factory=lambda: {"phi": 0.7, "df": 4.0})
    variance_range: tuple[float, float] = (1.0, 2.0)
    variance_mode: str = "piecewise"
    segments: int = 4

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NoiseConfig":
        return cls(
            type=str(data.get("type", "gaussian")),
            params=dict(data.get("params") or {}),
            variance_range=_as_pair(data.get("variance_range"), (1.0, 1.0)),
            variance_mode=str(data.get("variance_mode", "piecewise")),
            segments=_as_int(data.get("segments"), 4),
        )


@dataclass
class DisturbanceConfig:
    missing_rate: float = 0.0
    outlier_rate: float = 0.0
    outlier_scale: float = 5.0
    quantization: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DisturbanceConfig":
        return cls(
            missing_rate=_as_float(data.get("missing_rate"), 0.0),
            outlier_rate=_as_float(data.get("outlier_rate"), 0.0),
            outlier_scale=_as_float(data.get("outlier_scale"), 5.0),
            quantization=_as_float(data.get("quantization"), 0.0),
        )


def default_components() -> list[ComponentConfig]:
    return [
        ComponentConfig("linear", 1.0, {"slope": 0.02, "intercept": 0.0}),
        ComponentConfig("sine", 1.0, {"amplitude": 5.0, "period": 120.0, "phase": 0.0}),
        ComponentConfig("constant", 1.0, {"level": 50.0}),
    ]


@dataclass
class GeneratorConfig:
    sample_rate: float = 1.0
    duration: float = 600.0
    start_time: float = 0.0
    seed: int = 42
    components: list[ComponentConfig] = field(default_factory=default_components)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GeneratorConfig":
        raw_components = data.get("components")
        if raw_components is None:
            components = default_components()
        else:
            components = [ComponentConfig.from_dict(item) for item in raw_components]
        return cls(
            sample_rate=_as_float(data.get("sample_rate"), 1.0),
            duration=_as_float(data.get("duration"), 600.0),
            start_time=_as_float(data.get("start_time"), 0.0),
            seed=_as_int(data.get("seed"), 42),
            components=components,
            noise=NoiseConfig.from_dict(data.get("noise") or {}),
            disturbance=DisturbanceConfig.from_dict(data.get("disturbance") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["noise"]["variance_range"] = list(self.noise.variance_range)
        return payload


@dataclass
class ARIMAConfig:
    auto: bool = False
    p: int = 2
    d: int = 1
    q: int = 1
    p_max: int = 2
    d_max: int = 1
    q_max: int = 2

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ARIMAConfig":
        return cls(
            auto=_as_bool(data.get("auto"), False),
            p=_as_int(data.get("p"), 2),
            d=_as_int(data.get("d"), 1),
            q=_as_int(data.get("q"), 1),
            p_max=_as_int(data.get("p_max"), 2),
            d_max=_as_int(data.get("d_max"), 1),
            q_max=_as_int(data.get("q_max"), 2),
        )


@dataclass
class LSTMConfig:
    lookback: int = 30
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    epochs: int = 100
    batch_size: int = 32
    lr: float = 0.01
    patience: int = 10
    train_ratio: float = 0.8
    seed: int = 42

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LSTMConfig":
        return cls(
            lookback=_as_int(data.get("lookback"), 30),
            hidden_size=_as_int(data.get("hidden_size"), 64),
            num_layers=_as_int(data.get("num_layers"), 2),
            dropout=_as_float(data.get("dropout"), 0.1),
            epochs=_as_int(data.get("epochs"), 100),
            batch_size=_as_int(data.get("batch_size"), 32),
            lr=_as_float(data.get("lr"), 0.01),
            patience=_as_int(data.get("patience"), 10),
            train_ratio=_as_float(data.get("train_ratio"), 0.8),
            seed=_as_int(data.get("seed"), 42),
        )


@dataclass
class ForecastConfig:
    test_ratio: float = 0.2
    horizon: int | None = None
    extra_horizon: int = 0
    seasonal: bool = True
    arima: ARIMAConfig = field(default_factory=ARIMAConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ForecastConfig":
        raw_horizon = data.get("horizon")
        horizon = None if raw_horizon in (None, "") else _as_int(raw_horizon, 0)
        return cls(
            test_ratio=_as_float(data.get("test_ratio"), 0.2),
            horizon=horizon,
            extra_horizon=_as_int(data.get("extra_horizon"), 0),
            seasonal=_as_bool(data.get("seasonal"), True),
            arima=ARIMAConfig.from_dict(data.get("arima") or {}),
            lstm=LSTMConfig.from_dict(data.get("lstm") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
