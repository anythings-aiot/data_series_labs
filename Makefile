PYTHON ?= python
PYTHON_BIN := $(shell command -v $(PYTHON) 2>/dev/null || echo $(PYTHON))
PORT ?= 8888
WEB_PORT ?= 5173
RUN_DIR := .run
LOG_TAIL ?= 40

.DEFAULT_GOAL := help

.PHONY: help install backend-start backend-stop backend-restart backend-log \
	web-install web-build web-start web-stop web-restart web-log \
	start dev stop status

help:
	@printf "用法: make <target>\n\n"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## 安装后端与前端依赖
	$(PYTHON) -m pip install -r requirements.txt
	cd web && npm install

$(RUN_DIR):
	@mkdir -p $(RUN_DIR)

backend-start: $(RUN_DIR) ## 后台启动 Tornado 服务
	@if [ -f $(RUN_DIR)/backend.pid ] && kill -0 `cat $(RUN_DIR)/backend.pid` 2>/dev/null; then \
		echo "后端已在运行 (PID `cat $(RUN_DIR)/backend.pid`)"; \
	else \
		PORT=$(PORT) nohup $(PYTHON) run.py > $(RUN_DIR)/backend.log 2>&1 & echo $$! > $(RUN_DIR)/backend.pid; \
		sleep 2; \
		if kill -0 `cat $(RUN_DIR)/backend.pid` 2>/dev/null; then \
			echo "后端已启动: http://127.0.0.1:$(PORT)  Python: $(PYTHON_BIN)  日志: $(RUN_DIR)/backend.log"; \
		else \
			echo "后端启动失败，日志如下:"; \
			tail -n $(LOG_TAIL) $(RUN_DIR)/backend.log; \
			rm -f $(RUN_DIR)/backend.pid; \
			exit 1; \
		fi; \
	fi

backend-stop: ## 停止 Tornado 服务
	@if [ -f $(RUN_DIR)/backend.pid ] && kill -0 `cat $(RUN_DIR)/backend.pid` 2>/dev/null; then \
		kill `cat $(RUN_DIR)/backend.pid`; \
		echo "后端已停止"; \
	else \
		echo "后端未运行"; \
	fi; \
	rm -f $(RUN_DIR)/backend.pid

backend-restart: backend-stop backend-start ## 重启 Tornado 服务

backend-log: ## 查看后端日志
	@tail -n $(LOG_TAIL) -f $(RUN_DIR)/backend.log

web-install: ## 只安装前端依赖
	cd web && npm install

web-build: ## 构建前端到 web/dist
	@if [ ! -x web/node_modules/.bin/vite ]; then echo "缺少前端依赖，请先执行 make install"; exit 1; fi
	cd web && npm run build

web-start: $(RUN_DIR) ## 后台启动 Vite 开发服务器
	@if [ ! -x web/node_modules/.bin/vite ]; then echo "缺少前端依赖，请先执行 make install"; exit 1; fi; \
	if [ -f $(RUN_DIR)/web.pid ] && kill -0 `cat $(RUN_DIR)/web.pid` 2>/dev/null; then \
		echo "前端已在运行 (PID `cat $(RUN_DIR)/web.pid`)"; \
	else \
		nohup bash -c 'cd web && exec ./node_modules/.bin/vite --host 127.0.0.1 --port $(WEB_PORT) --strictPort' > $(RUN_DIR)/web.log 2>&1 & echo $$! > $(RUN_DIR)/web.pid; \
		sleep 3; \
		if kill -0 `cat $(RUN_DIR)/web.pid` 2>/dev/null; then \
			echo "前端已启动: http://127.0.0.1:$(WEB_PORT)  日志: $(RUN_DIR)/web.log"; \
		else \
			echo "前端启动失败，日志如下:"; \
			tail -n $(LOG_TAIL) $(RUN_DIR)/web.log; \
			rm -f $(RUN_DIR)/web.pid; \
			exit 1; \
		fi; \
	fi

web-stop: ## 停止 Vite 开发服务器
	@if [ -f $(RUN_DIR)/web.pid ] && kill -0 `cat $(RUN_DIR)/web.pid` 2>/dev/null; then \
		kill `cat $(RUN_DIR)/web.pid`; \
		echo "前端已停止"; \
	else \
		echo "前端未运行"; \
	fi; \
	rm -f $(RUN_DIR)/web.pid; \
	lsof -ti tcp:$(WEB_PORT) 2>/dev/null | xargs -n1 kill 2>/dev/null || true

web-restart: web-stop web-start ## 重启 Vite 开发服务器

web-log: ## 查看前端日志
	@tail -n $(LOG_TAIL) -f $(RUN_DIR)/web.log

start: web-build backend-start ## 生产模式：构建前端并启动后端
	@echo "页面地址: http://127.0.0.1:$(PORT)"

dev: backend-start web-start ## 开发模式：后端 + Vite 热更新
	@echo "开发地址: http://127.0.0.1:$(WEB_PORT)  接口地址: http://127.0.0.1:$(PORT)"

stop: backend-stop web-stop ## 停止后端与前端

status: ## 查看后端与前端运行状态
	@for name in backend web; do \
		if [ -f $(RUN_DIR)/$$name.pid ] && kill -0 `cat $(RUN_DIR)/$$name.pid` 2>/dev/null; then \
			echo "$$name: 运行中 (PID `cat $(RUN_DIR)/$$name.pid`)"; \
		else \
			echo "$$name: 未运行"; \
		fi; \
	done
