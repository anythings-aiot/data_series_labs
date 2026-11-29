from __future__ import annotations

import logging
import time
from dataclasses import replace

from ..generator.config import ForecastConfig
from .arima_model import fit_arima
from .lstm_model import fit_lstm
from .metrics import describe_series, forecast_metrics
from .preprocess import clean_series
from .runlog import add_step, elapsed_ms
from .seasonality import detect_period

logger = logging.getLogger(__name__)

MIN_TRAIN = 8


def resolve_horizon(cfg: ForecastConfig, count: int) -> int:
    if cfg.horizon:
        return int(cfg.horizon)
    return max(5, int(round(count * cfg.test_ratio)))


def run_forecast(series: dict, forecast: ForecastConfig, source_note: str) -> dict:
    overall_start = time.perf_counter()
    logs: list[dict] = []

    add_step(logs, "generate", source_note, 0.0)

    started = time.perf_counter()
    clean, missing = clean_series(series["y"])
    add_step(logs, "preprocess", f"预处理完成，缺失 {missing} 个点", elapsed_ms(started))

    count = len(clean)
    horizon = min(resolve_horizon(forecast, count), max(2, count - MIN_TRAIN))
    split = count - horizon
    if split < MIN_TRAIN:
        raise ValueError(f"训练段过短: 总样本 {count}，预测步数 {horizon}")
    train = clean[:split]
    test = clean[split:]
    extra_horizon = max(0, int(forecast.extra_horizon))
    steps = len(test) + extra_horizon
    lookback = min(forecast.lstm.lookback, max(2, len(train) - 4))
    lstm_config = forecast.lstm if lookback == forecast.lstm.lookback else replace(forecast.lstm, lookback=lookback)
    split_note = f"切分完成：训练 {len(train)}，测试 {len(test)}"
    if extra_horizon:
        split_note += f"，纯预测外推 {extra_horizon} 步"
    if lookback != forecast.lstm.lookback:
        split_note += f"，滑动窗口收缩为 {lookback}"
    add_step(logs, "split", split_note, 0.0)
    logger.info("开始预测: 样本=%d 训练=%d 测试=%d", count, len(train), len(test))

    started = time.perf_counter()
    period = detect_period(train) if forecast.seasonal else None
    if period:
        seasonal_message = f"检测到主周期 {period:g}，ARIMA 使用季节项，LSTM 加入周期特征"
    else:
        seasonal_message = "未检测到显著周期，使用非季节模型"
    add_step(logs, "seasonal", seasonal_message, elapsed_ms(started))

    arima_result = fit_arima(train, steps, forecast.arima, period)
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

    lstm_result = fit_lstm(train, steps, lstm_config, period)
    if lstm_result.get("error"):
        lstm_message = f"LSTM 训练失败：{lstm_result['error']}"
    else:
        early = "，提前停止" if lstm_result["epochs_run"] < lstm_config.epochs else ""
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
        arima_result["metrics"] = forecast_metrics(test, arima_result["forecast"][: len(test)])
    if lstm_result.get("forecast") and lstm_result["forecast"][0] is not None:
        lstm_result["metrics"] = forecast_metrics(test, lstm_result["forecast"][: len(test)])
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
        "extra_horizon": extra_horizon,
        "total_horizon": steps,
        "seasonal_period": period,
        "test_actual": [round(float(v), 6) for v in test],
        "stats": stats,
        "arima": arima_result,
        "lstm": lstm_result,
        "logs": logs,
        "total_ms": round(total_ms, 1),
    }
