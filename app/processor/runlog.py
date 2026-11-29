from __future__ import annotations

import time
from datetime import datetime


def now_text() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def add_step(logs: list[dict], stage: str, message: str, duration_ms: float) -> None:
    logs.append(
        {
            "stage": stage,
            "message": message,
            "time": now_text(),
            "elapsed_ms": round(max(float(duration_ms), 0.0), 1),
        }
    )
