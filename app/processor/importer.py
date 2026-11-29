from __future__ import annotations

import math
from typing import Any


class SeriesError(ValueError):
    """导入序列的数据格式错误。"""


def _normalize_time(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        if number.is_integer():
            return str(int(number))
        return str(number)
    return str(value).strip()


def _normalize_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    return number if math.isfinite(number) else None


def build_imported_series(payload: dict[str, Any]) -> dict:
    """把前端选列后的 CSV 数据整理成统一序列结构。"""
    t_values = payload.get("t")
    y_values = payload.get("y")
    if not isinstance(t_values, list) or not isinstance(y_values, list):
        raise SeriesError("导入数据需要 t 和 y 两个数组")
    if len(t_values) != len(y_values):
        raise SeriesError(f"时间轴与数据长度不一致：{len(t_values)} vs {len(y_values)}")
    if not t_values:
        raise SeriesError("导入数据为空")

    t = [_normalize_time(value) for value in t_values]
    y = [_normalize_value(value) for value in y_values]
    valid = sum(value is not None for value in y)
    if valid == 0:
        raise SeriesError("数据列没有有效的浮点值")

    return {
        "meta": {
            "source": "csv",
            "count": len(t),
            "time_label": str(payload.get("time_label") or "").strip(),
            "value_label": str(payload.get("value_label") or "").strip(),
            "series_name": str(payload.get("series_name") or "").strip() or "实测值",
            "valid": valid,
            "missing": len(y) - valid,
        },
        "t": t,
        "baseline": None,
        "noise": None,
        "y": y,
    }


def describe_source(series: dict) -> str:
    meta = series.get("meta") or {}
    time_label = meta.get("time_label") or "未命名"
    value_label = meta.get("value_label") or "未命名"
    return (
        f"导入 CSV 序列 {meta.get('count', 0)} 个点"
        f"（时间轴 {time_label}，数据 {value_label}，缺失 {meta.get('missing', 0)} 个）"
    )
