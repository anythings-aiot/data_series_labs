from __future__ import annotations

import logging
import time
import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from ..generator.config import ARIMAConfig
from .metrics import empty_metrics

logger = logging.getLogger(__name__)


def _to_list(values) -> list[float | None]:
    return [round(float(v), 6) if np.isfinite(v) else None for v in np.asarray(values, dtype=float)]


def _candidate_orders(cfg: ARIMAConfig) -> list[tuple[int, int, int]]:
    if not cfg.auto:
        return [(max(0, cfg.p), max(0, cfg.d), max(0, cfg.q))]
    return [
        (p, d, q)
        for p in range(max(0, cfg.p_max) + 1)
        for d in range(max(0, cfg.d_max) + 1)
        for q in range(max(0, cfg.q_max) + 1)
    ]


def fit_arima(train: np.ndarray, horizon: int, cfg: ARIMAConfig) -> dict:
    started = time.perf_counter()
    orders = _candidate_orders(cfg)
    best_result = None
    best_order = None
    last_error = None

    for order in orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = ARIMA(np.asarray(train, dtype=float), order=order).fit()
            if np.isfinite(result.aic) and (best_result is None or result.aic < best_result.aic):
                best_result = result
                best_order = order
        except Exception as exc:
            last_error = f"{order}: {exc}"

    if best_result is None:
        logger.warning("ARIMA 拟合失败: %s", last_error)
        return {
            "error": last_error or "ARIMA 拟合失败",
            "order": None,
            "aic": None,
            "bic": None,
            "fitted": [None] * len(train),
            "forecast": [None] * horizon,
            "conf_int": {"lower": [None] * horizon, "upper": [None] * horizon},
            "metrics": empty_metrics(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }

    try:
        prediction = best_result.get_forecast(steps=horizon)
        mean = prediction.predicted_mean
        conf = np.asarray(prediction.conf_int(alpha=0.05))
        lower = conf[:, 0]
        upper = conf[:, 1]
    except Exception as exc:
        logger.warning("ARIMA 预测失败: %s", exc)
        mean = np.full(horizon, np.nan)
        lower = np.full(horizon, np.nan)
        upper = np.full(horizon, np.nan)

    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    logger.info("ARIMA 完成 order=%s aic=%.2f 耗时=%.0fms", best_order, best_result.aic, elapsed)
    return {
        "error": None,
        "order": list(best_order),
        "aic": float(best_result.aic),
        "bic": float(best_result.bic),
        "fitted": _to_list(best_result.fittedvalues),
        "forecast": _to_list(mean),
        "conf_int": {"lower": _to_list(lower), "upper": _to_list(upper)},
        "metrics": empty_metrics(),
        "elapsed_ms": elapsed,
    }
