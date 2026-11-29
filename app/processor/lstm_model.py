from __future__ import annotations

import logging
import time

import numpy as np
import torch
from torch import nn

from ..generator.config import LSTMConfig
from .metrics import empty_metrics

logger = logging.getLogger(__name__)


class _LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


def _pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_windows(seq: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.stack([seq[i:i + lookback] for i in range(len(seq) - lookback)])
    ys = seq[lookback:]
    return xs, ys


def _to_list(values: np.ndarray) -> list[float | None]:
    return [round(float(v), 6) if np.isfinite(v) else None for v in values]


def fit_lstm(train: np.ndarray, horizon: int, cfg: LSTMConfig) -> dict:
    started = time.perf_counter()
    lookback = max(2, int(cfg.lookback))
    epochs = max(1, int(cfg.epochs))
    hidden_size = max(4, int(cfg.hidden_size))
    num_layers = max(1, int(cfg.num_layers))
    batch_size = max(1, int(cfg.batch_size))
    patience = max(1, int(cfg.patience))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _pick_device()

    series = np.asarray(train, dtype=float)
    mean = float(np.mean(series))
    std = float(np.std(series))
    if not np.isfinite(std) or std <= 1e-9:
        std = 1.0
    scaled = (series - mean) / std

    if len(scaled) <= lookback + 3:
        logger.warning("LSTM 训练段过短: len=%d lookback=%d", len(scaled), lookback)
        return {
            "error": "训练段长度不足，无法构造滑动窗口",
            "device": device.type,
            "lookback": lookback,
            "epochs_run": 0,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "fitted": [None] * len(series),
            "forecast": [None] * horizon,
            "loss_curve": [],
            "metrics": empty_metrics(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }

    xs, ys = _make_windows(scaled, lookback)
    total = len(xs)
    cut = int(total * min(max(cfg.train_ratio, 0.5), 0.95))
    cut = max(1, min(cut, total - 1))

    x_train = torch.tensor(xs[:cut, :, None], dtype=torch.float32, device=device)
    y_train = torch.tensor(ys[:cut, None], dtype=torch.float32, device=device)
    x_val = torch.tensor(xs[cut:, :, None], dtype=torch.float32, device=device)
    y_val = torch.tensor(ys[cut:, None], dtype=torch.float32, device=device)
    x_all = torch.tensor(xs[:, :, None], dtype=torch.float32, device=device)

    model = _LSTMForecaster(hidden_size, num_layers, float(cfg.dropout)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    loss_fn = nn.MSELoss()

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    stale = 0
    loss_curve: list[dict] = []
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train), device=device)
        total_loss = 0.0
        for start in range(0, len(x_train), batch_size):
            batch_idx = permutation[start:start + batch_size]
            optimizer.zero_grad()
            prediction = model(x_train[batch_idx])
            loss = loss_fn(prediction, y_train[batch_idx])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_idx)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val).item())
        train_loss = total_loss / len(x_train)
        loss_curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        epochs_run = epoch

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        fitted_scaled = model(x_all).squeeze(-1).cpu().numpy()
    fitted = [None] * lookback + list(fitted_scaled * std + mean)

    window = scaled[-lookback:].copy()
    forecasts = []
    with torch.no_grad():
        for _ in range(horizon):
            tensor = torch.tensor(window[-lookback:], dtype=torch.float32, device=device).view(1, lookback, 1)
            next_value = float(model(tensor).item())
            forecasts.append(next_value)
            window = np.append(window, next_value)

    forecast = list(np.asarray(forecasts) * std + mean)
    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    logger.info(
        "LSTM 完成 device=%s epochs=%d/%d best_val=%.6f 耗时=%.0fms",
        device.type, epochs_run, epochs, best_val, elapsed,
    )

    return {
        "error": None,
        "device": device.type,
        "lookback": lookback,
        "epochs_run": epochs_run,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "fitted": _to_list(np.asarray([np.nan if v is None else v for v in fitted], dtype=float)),
        "forecast": _to_list(np.asarray(forecast, dtype=float)),
        "loss_curve": loss_curve,
        "metrics": empty_metrics(),
        "elapsed_ms": elapsed,
    }
