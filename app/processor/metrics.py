from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller


def empty_metrics() -> dict:
    return {"mae": None, "rmse": None, "mape": None, "r2": None}


def forecast_metrics(actual, predicted) -> dict:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(a) != len(p):
        return empty_metrics()
    mask = np.isfinite(a) & np.isfinite(p)
    a, p = a[mask], p[mask]
    if len(a) == 0:
        return empty_metrics()
    error = a - p
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    nonzero = np.abs(a) > 1e-9
    mape = float(np.mean(np.abs(error[nonzero] / a[nonzero])) * 100.0) if nonzero.any() else None
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def describe_series(arr: np.ndarray, missing: int) -> dict:
    a = np.asarray(arr, dtype=float)
    adf_pvalue = None
    if len(a) >= 20 and float(np.std(a)) > 0:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_pvalue = float(adfuller(a, autolag="AIC")[1])
        except Exception:
            adf_pvalue = None
    return {
        "count": int(len(a)),
        "missing": int(missing),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "min": float(np.min(a)),
        "q25": float(np.percentile(a, 25)),
        "q50": float(np.percentile(a, 50)),
        "q75": float(np.percentile(a, 75)),
        "max": float(np.max(a)),
        "skew": _finite(stats.skew(a)),
        "kurtosis": _finite(stats.kurtosis(a)),
        "adf_pvalue": adf_pvalue,
    }
