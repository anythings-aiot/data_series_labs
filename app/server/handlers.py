from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import tornado.web

from ..generator.config import ForecastConfig, GeneratorConfig
from ..generator.sampler import generate_series
from ..processor.metrics import describe_series
from ..processor.pipeline import run_forecast
from ..processor.preprocess import clean_series
from ..processor.runlog import add_step, elapsed_ms
from ..schemas import ConfigError, default_payload, validate_forecast, validate_generator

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


class GenerateHandler(ApiHandler):
    async def post(self) -> None:
        try:
            body = self.read_json()
            raw = body.get("generator") if "generator" in body else body
            config = GeneratorConfig.from_dict(raw or {})
            validate_generator(config)
            logs: list[dict] = []
            started = time.perf_counter()
            series = await self.run_calc(lambda: generate_series(config))
            meta = series["meta"]
            add_step(
                logs,
                "generate",
                f"生成序列 {meta['count']} 个点（{meta['sample_rate']} Hz，{meta['duration']:g} 秒，seed {meta['seed']}）",
                elapsed_ms(started),
            )
            started = time.perf_counter()
            clean, missing = clean_series(series["y"])
            stats = describe_series(clean, missing)
            add_step(logs, "describe", f"描述统计完成，缺失 {missing} 个点", elapsed_ms(started))
        except Exception as exc:
            self.fail(exc)
            return
        self.write_json({"series": series, "stats": stats, "logs": logs})


class ForecastHandler(ApiHandler):
    async def post(self) -> None:
        try:
            body = self.read_json()
            generator = GeneratorConfig.from_dict(body.get("generator") or body)
            forecast = ForecastConfig.from_dict(body.get("forecast") or {})
            validate_generator(generator)
            validate_forecast(generator, forecast)
            result = await self.run_calc(lambda: run_forecast(generator, forecast))
        except Exception as exc:
            self.fail(exc)
            return
        self.write_json(result)
