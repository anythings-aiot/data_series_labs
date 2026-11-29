from __future__ import annotations

import numpy as np
import pandas as pd


def clean_series(values: list[float | None]) -> tuple[np.ndarray, int]:
    arr = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    missing = int(np.isnan(arr).sum())
    if missing == len(arr):
        raise ValueError("序列全部缺失，无法处理")
    if missing > 0:
        arr = pd.Series(arr).interpolate(limit_direction="both").to_numpy(dtype=float)
    return arr, missing
