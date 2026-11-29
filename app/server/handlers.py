from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import tornado.web

from ..generator.config import ForecastConfig, GeneratorConfig
from ..generator.sampler import generate_series
from ..processor.importer import SeriesError, build_imported_series, describe_source
from ..processor.metrics import describe_series
from ..processor.pipeline import run_forecast
from ..processor.preprocess import clean_series
from ..processor.runlog import add_step, elapsed_ms
from ..schemas import (
    ConfigError,
    default_payload,
    validate_forecast,
    validate_forecast_count,
    validate_generator,
)

logger = logging.getLogger(__name__)

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="calc")


class ApiHandler(tornado.web.RequestHandler):
    def set_default_headers(self) -> None:
        self.set_header("Content-Type", "application/json; charset=UTF-8")
        self.set_header("Cache-Control", "no-store")

    def write_json(self, payload: dict, status: int = 200) -> None:
        self.set_status(status)
        self.write(json.dumps(payload, ensure_ascii=False))

    def read_json(self) -> dict:
        if not self.request.body:
            return {}
        try:
            data = json.loads(self.request.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigError("body", f"请求体不是合法 JSON: {exc}")
        if not isinstance(data, dict):
            raise ConfigError("body", "请求体必须是 JSON 对象")
        return data

    async def run_calc(self, fn):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_EXECUTOR, fn)

    def fail(self, exc: Exception) -> None:
        if isinstance(exc, ConfigError):
            self.write_json({"error": {"field": exc.field, "message": exc.message}}, 400)
        else:
            logger.exception("请求处理失败")
            self.write_json({"error": {"field": "server", "message": str(exc)}}, 500)


class HealthHandler(ApiHandler):
    def get(self) -> None:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.write_json({"status": "ok", "torch": torch.__version__, "device": device})


class DefaultsHandler(ApiHandler):
    def get(self) -> None:
        self.write_json(default_payload())


def _generator_note(series: dict) -> str:
    meta = series["meta"]
    return (
        f"生成序列 {meta['count']} 个点"
        f"（{meta['sample_rate']} Hz，{meta['duration']:g} 秒，seed {meta['seed']}）"
    )


def _is_csv(body: dict) -> bool:
    return str(body.get("source") or "").lower() == "csv"


class GenerateHandler(ApiHandler):
    async def post(self) -> None:
        try:
            body = self.read_json()
            logs: list[dict] = []
            if _is_csv(body):
                series = build_imported_series(body.get("series") or {})
                add_step(logs, "generate", describe_source(series), 0.0)
            else:
                raw = body.get("generator") if "generator" in body else body
                config = GeneratorConfig.from_dict(raw or {})
                validate_generator(config)
                started = time.perf_counter()
                series = await self.run_calc(lambda: generate_series(config))
                add_step(logs, "generate", _generator_note(series), elapsed_ms(started))
            started = time.perf_counter()
            clean, missing = clean_series(series["y"])
            stats = describe_series(clean, missing)
            add_step(logs, "describe", f"描述统计完成，缺失 {missing} 个点", elapsed_ms(started))
        except SeriesError as exc:
            self.write_json({"error": {"field": "series", "message": str(exc)}}, 400)
            return
        except Exception as exc:
            self.fail(exc)
            return
        self.write_json({"series": series, "stats": stats, "logs": logs})


class ForecastHandler(ApiHandler):
    async def post(self) -> None:
        try:
            body = self.read_json()
            forecast = ForecastConfig.from_dict(body.get("forecast") or {})
            if _is_csv(body):
                series = build_imported_series(body.get("series") or {})
                validate_forecast_count(len(series["y"]), forecast)
                source_note = describe_source(series)
            else:
                generator = GeneratorConfig.from_dict(body.get("generator") or body)
                validate_generator(generator)
                validate_forecast(generator, forecast)
                series = await self.run_calc(lambda: generate_series(generator))
                source_note = _generator_note(series)
            result = await self.run_calc(lambda: run_forecast(series, forecast, source_note))
        except Exception as exc:
            self.fail(exc)
            return
        self.write_json(result)
