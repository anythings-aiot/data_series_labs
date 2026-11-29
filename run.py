from __future__ import annotations

import logging
import os

import tornado.ioloop

from app.server.app import ROOT, make_app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    port = int(os.environ.get("PORT", "8888"))
    dist_index = os.path.join(ROOT, "web", "dist", "index.html")
    if not os.path.exists(dist_index):
        logging.warning("前端未构建，先执行: cd web && npm install && npm run build")

    app = make_app()
    app.listen(port, address="127.0.0.1")
    logging.info("服务已启动: http://127.0.0.1:%d", port)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
