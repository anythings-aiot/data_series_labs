from __future__ import annotations

import logging
import time

from ..generator.config import ForecastConfig, GeneratorConfig
from ..generator.sampler import generate_series
from .arima_model import fit_arima
from .lstm_model import fit_lstm
from .metrics import describe_series, forecast_metrics
from .preprocess import clean_series
from .runlog import add_step, elapsed_ms
from .seasonality import detect_period

logger = logging.getLogger(__name__)


def resolve_horizon(cfg: ForecastConfig, count: int) -> int:
    if cfg.horizon:
        return int(cfg.horizon)
    return max(5, int(round(count * cfg.test_ratio)))


def run_forecast(generator: GeneratorConfig, forecast: ForecastConfig) -> dict:
    overall_start = time.perf_counter()
    logs: list[dict] = []

    started = time.perf_counter()
    series = generate_series(generator)
    meta = series["meta"]
    add_step(
        logs,
        "generate",
        f"生成序列 {meta['count']} 个点（{meta['sample_rate']} Hz，{meta['duration']:g} 秒，seed {meta['seed']}）",
        elapsed_ms(started),
    )

    started = time.perf_counter()
    clean, missing = clean_series(series["y"])
    add_step(logs, "preprocess", f"预处理完成，缺失 {missing} 个点", elapsed_ms(started))

    count = len(clean)
    horizon = resolve_horizon(forecast, count)
    split = count - horizon
    if split < 10:
        raise ValueError(f"训练段过短: 总样本 {count}，预测步数 {horizon}")
    train = clean[:split]
    test = clean[split:]
    add_step(logs, "split", f"切分完成：训练 {len(train)}，测试 {len(test)}", 0.0)
    logger.info("开始预测: 样本=%d 训练=%d 测试=%d", count, len(train), len(test))

    started = time.perf_counter()
    period = detect_period(train) if forecast.seasonal else None
    if period:
        seasonal_message = f"检测到主周期 {period:g}，ARIMA 使用季节项，LSTM 加入周期特征"
    else:
        seasonal_message = "未检测到显著周期，使用非季节模型"
    add_step(logs, "seasonal", seasonal_message, elapsed_ms(started))

    arima_result = fit_arima(train, len(test), forecast.arima, period)
    if arima_result.get("order"):
        mode = "自动定阶" if forecast.arima.auto else "手动阶数"
        seasonal_note = f"，季节周期 {period:g}" if period else ""
        arima_message = (
            f"ARIMA {mode}完成，选中 {tuple(arima_result['order'])}{seasonal_note}，"
            f"AIC {arima_result['aic']:.2f}"
        )
    else:
        arima_message = f"ARIMA 拟合失败：{arima_result.get('error')}"
    add_step(logs, "arima", arima_message, arima_result.get("elapsed_ms", 0.0))

    lstm_result = fit_lstm(train, len(test), forecast.lstm, period)
    if lstm_result.get("error"):
        lstm_message = f"LSTM 训练失败：{lstm_result['error']}"
    else:
        early = "，提前停止" if lstm_result["epochs_run"] < forecast.lstm.epochs else ""
        lstm_message = (
            f"LSTM 训练 {lstm_result['epochs_run']} 轮{early}，"
            f"设备 {lstm_result.get('device', 'cpu')}"
        )
    add_step(logs, "lstm", lstm_message, lstm_result.get("elapsed_ms", 0.0))

    started = time.perf_counter()
    if arima_result.get("fitted"):
        arima_result["fit_metrics"] = forecast_metrics(train, arima_result["fitted"])
    if lstm_result.get("fitted"):
        lstm_result["fit_metrics"] = forecast_metrics(train, lstm_result["fitted"])
    if arima_result.get("forecast") and arima_result["forecast"][0] is not None:
        arima_result["metrics"] = forecast_metrics(test, arima_result["forecast"])
    if lstm_result.get("forecast") and lstm_result["forecast"][0] is not None:
        lstm_result["metrics"] = forecast_metrics(test, lstm_result["forecast"])
    add_step(
        logs,
        "metrics",
        "指标计算完成（拟合段与预测段：MAE / RMSE / MAPE / R²）",
        elapsed_ms(started),
    )

    started = time.perf_counter()
    stats = describe_series(clean, missing)
    add_step(logs, "describe", "描述统计完成", elapsed_ms(started))

    total_ms = elapsed_ms(overall_start)
    add_step(logs, "done", f"全部完成，总耗时 {total_ms / 1000:.2f} 秒", total_ms)

    return {
        "series": series,
        "split_index": split,
        "horizon": len(test),
        "seasonal_period": period,
        "test_actual": [round(float(v), 6) for v in test],
        "stats": stats,
        "arima": arima_result,
        "lstm": lstm_result,
        "logs": logs,
        "total_ms": round(total_ms, 1),
    }
