from __future__ import annotations

import os

import tornado.web

from .handlers import DefaultsHandler, ForecastHandler, GenerateHandler, HealthHandler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_app(debug: bool = False) -> tornado.web.Application:
    static_dir = os.path.join(ROOT, "web", "dist")
    handlers = [
        (r"/api/health", HealthHandler),
        (r"/api/defaults", DefaultsHandler),
        (r"/api/generate", GenerateHandler),
        (r"/api/forecast", ForecastHandler),
        (r"/(.*)", tornado.web.StaticFileHandler, {"path": static_dir, "default_filename": "index.html"}),
    ]
    return tornado.web.Application(handlers, debug=debug)
