# 时序预测实验台

用合成数据或导入的 CSV 时序数据对比 ARIMA 与 LSTM 的时序拟合和预测效果。后端 Tornado 负责生成/读取数据、训练模型，前端 Vue3 + ECharts 负责参数设置和结果展示。

## 功能

- 数据发生器：基准曲线（常数、线性、正弦、阶跃、高斯脉冲、指数衰减、分段线性）+ 噪声（高斯、均匀、t 分布、AR(1)）+ 方差范围与采样率设置，可选缺失、异常点、量化扰动。
- CSV 导入：读取首行表头后选择时间轴字段与浮点数据字段，可指定序列名称并选择是否倒序；空值或非数值按缺失插值，数据量较少时自动收缩预测步数与 LSTM 滑动窗口。
- 数据处理器：同一条序列分别跑 ARIMA 和 LSTM，自动检测主周期并启用季节项，输出拟合曲线、预测曲线、ARIMA 置信区间与评价指标。
- WebUI：参数面板、原始序列图、预测对比图、指标表、数据描述、LSTM 损失曲线、运行日志（步骤与耗时）。
- 结果可导出 CSV 和图表 PNG。

预测实验台的数据可来自内置发生器，也可在页面导入带表头的 CSV，不依赖数据库；固定 seed 后同一组参数得到同一条序列。另可运行 `data/gz_engery/download_data.py` 下载广州市全社会用电量月度数据，保存到同目录的 `guangzhou_energy.csv`。运行前可修改脚本中的 `TOKEN`，程序会跳过 CSV 中已有月份，并确保请求间隔至少 2 秒。`REVERSE_CSV_ORDER = True` 时会将 CSV 按月份从早到晚排序；改为 `False` 则按从晚到早排序，且会整理已有数据。

## 截图
![main_ui](docs/screen.jpg)

## 技术背景说明
[技术背景](docs/technical-background.md)

## 环境

- Python 3.13（当前终端环境即可）
- Node 20+
- MacOS 上 LSTM 优先使用 MPS，没有则用 CPU

## 安装

```bash
make install
```

等价于：

```bash
python3 -m pip install -r requirements.txt
cd web && npm install
```

## 启动

```bash
make start        # 构建前端并后台启动后端，访问 http://127.0.0.1:8888
make dev          # 后端 + Vite 热更新，访问 http://127.0.0.1:5173
make stop         # 停止后端与前端
make status       # 查看运行状态
make backend-log  # 跟踪后端日志
make web-log      # 跟踪前端日志
```

端口和解释器可覆盖：

```bash
make dev PORT=9000 WEB_PORT=5174 PYTHON=/path/to/python
```

运行状态与日志放在 `.run/` 目录。

## 使用

1. 左侧选择数据来源。合成数据：设置采样率、时长、基准曲线组件、噪声和扰动；导入 CSV：选择文件后指定时间轴字段与浮点数据字段（首行为表头，至少 20 行有效数据）。
2. 点「生成数据 / 载入数据」查看原始序列和描述统计。
3. 点「运行预测」，查看 ARIMA 与 LSTM 的拟合、预测、指标和运行日志。
4. 需要时导出 CSV 或图表图片。

预测步数默认按测试集比例取，填了「预测步数」时以它为准；样本不足时会自动收缩到训练段可容纳的范围。「纯预测步数」会在测试集之后继续外推，只展示预测曲线并参与导出，不参与指标计算。


## 目录结构

```text
arima_lstm/
├── app/
│   ├── generator/      # 基准曲线、噪声、采样
│   ├── processor/      # 预处理、ARIMA、LSTM、指标、流程
│   ├── server/         # Tornado 路由与静态资源
│   └── schemas.py      # 参数校验
├── web/                # Vue3 + Vite + ECharts
├── docs/               # 技术背景
├── Makefile
├── requirements.txt
└── run.py
```

## 说明

- ARIMA 定阶由后端遍历 `p/d/q` 并按 AIC 选择，不使用 pmdarima；开启季节项时先用线性趋势与谐波最小二乘拟合出小数周期与季节分量，再对残差建模。
- LSTM 是单步预测加递归外推，开启季节项时额外输入 sin/cos 周期特征；训练段内部按时间顺序切出验证集，验证损失不再下降时提前停止。
- 两个模型使用同一份数据、同一个切分点、同一组指标，结果可直接对比。
