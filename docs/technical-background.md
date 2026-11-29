# 时序预测系统技术背景：合成数据发生器 + ARIMA / LSTM 对比

## 1. 文档目的与范围

本文说明这个时序预测系统的数据从哪来、怎么被处理、界面展示什么，作为后续编码的依据。

包含三部分：

- 数据发生器：用可配置的基准曲线加噪声，按指定频率和时长生成等间隔时间序列。
- 数据处理器：对同一条序列分别跑 ARIMA 和 LSTM，输出拟合曲线、预测曲线与评价指标。
- WebUI：设置发生器参数和模型参数，展示数据曲线、预测曲线和数据描述。

不包含：真实设备数据接入、数据库存储、多用户与权限、模型持久化部署。

## 2. 数据处理来源确认

### 2.1 结论

系统只使用内置数据发生器生成的合成序列，不读取外部数据文件、数据库或消息队列。每次请求携带完整的发生器参数与随机种子，服务端按参数现场生成序列，再交给 ARIMA 和 LSTM 处理。也就是说，数据来源是确定的、可复现的、与外部环境解耦的。

### 2.2 数据链路

```
发生器参数(JSON) + seed
        │
        ▼
[数据发生器] 基准曲线 + 噪声 + 质量扰动  →  等间隔序列 y(t)
        │
        ├──────────────┬──────────────┐
        ▼              ▼              ▼
   描述统计        ARIMA 分支      LSTM 分支
   (均值/方差/      (差分+定阶      (滑窗+标准化+
    分位数/ADF)      (AIC)+预测)     训练+递归预测)
        │              │              │
        └──────────────┴──────────────┘
                       ▼
             统一指标 + 曲线数据
                       ▼
                Tornado API → Vue3 WebUI
```

同一条 `y(t)` 同时进入两个模型，训练段和测试段切分完全一致，因此指标可以横向比较。

### 2.3 为什么只用合成数据

- 可控：基准曲线的形状、噪声强度、采样率都能逐项调节，方便观察模型在不同信号形态下的表现。
- 可复现：固定 seed 后同参数生成同一条序列，问题定位不依赖外部数据。
- 可评估：合成数据知道真实的基准曲线，可以同时看模型对趋势的拟合和对噪声的抑制。
- 边界清晰：先把发生器、处理器、界面三段链路跑通，真实数据接入时只需替换数据入口，处理链路不需要改。

代价是合成数据与真实 IoT 数据存在分布差异，例如真实的突变、缺失和长周期规律。这一点在扩展点上预留了替换点，不作为本期范围。

## 3. 系统总体架构

后端 Tornado 提供 HTTP 接口和静态资源，前端 Vue3 单页应用负责参数输入与图表展示，计算全部在后端进程内完成。

```
┌──────────────────────────────────────────────┐
│ 浏览器 Vue3 (Vite 构建)                        │
│  参数面板 │ ECharts 曲线 │ 指标卡 │ 描述统计表    │
└───────────────────┬──────────────────────────┘
                    │ JSON over HTTP
┌───────────────────▼──────────────────────────┐
│ Tornado 服务                                   │
│  /api/defaults   返回默认参数                   │
│  /api/generate   生成序列 + 描述统计             │
│  /api/forecast   生成 + ARIMA + LSTM + 指标     │
│  静态文件: web/dist                              │
└───────────────────┬──────────────────────────┘
                    │ 进程内调用
┌───────────────────▼──────────────────────────┐
│ 计算层                                         │
│  generator: 基准曲线 / 噪声 / 采样 / 扰动        │
│  processor: 预处理 / ARIMA / LSTM / 指标        │
└──────────────────────────────────────────────┘
```

设计约束：

- 服务无状态，不保存上一轮结果；同一份参数加 seed 一定得到同一结果。
- 计算同步执行，接口直接返回结果。LSTM 在小样本上训练控制在数秒内，超出范围时前端提示缩短序列或降低训练轮数。
- 发生器与处理器之间只通过数组和参数对象交互，两者不共享全局状态。

## 4. 数据发生器

### 4.1 时间轴与采样参数

三个参数决定时间轴，全部放在生成器配置的顶层：

| 参数 | 含义 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `sample_rate` | 采样率 / 数据频率，单位 Hz | 1.0 | 每秒采样点数，必须大于 0 |
| `duration` | 序列时长，单位秒 | 600 | 必须大于 0 |
| `start_time` | 起始时间戳，单位秒 | 0 | 只影响输出时间轴的绝对位置 |
| `seed` | 随机种子 | 42 | 整数，固定后结果可复现 |

推导规则：

- 采样间隔 `dt = 1 / sample_rate`
- 样本数 `N = floor(duration * sample_rate) + 1`
- 时间戳 `t[i] = start_time + i * dt`

采样率是最容易混淆的点，这里明确：`sample_rate` 是每秒点数，不是"采样周期"。20 Hz 表示每秒 20 个点，间隔 50 ms。如果用户更习惯填采样间隔，前端在输入框旁边实时显示换算后的 `dt` 和样本数，避免二次理解。当 `duration * sample_rate` 不是整数时按向下取整，并在响应里返回实际的 `N`。

### 4.2 基准曲线发生器

基准曲线由若干组件相加得到，每个组件形如 `{type, weight, params}`，用户可以增删组件。组件库固定为以下几种，参数定义清晰，后续加组件只需新增一个函数并在注册表登记：

| type | 参数 | 生成公式 |
| --- | --- | --- |
| `constant` | `level` | `y = level` |
| `linear` | `slope`, `intercept` | `y = slope * t + intercept` |
| `sine` | `amplitude`, `period`, `phase` | `y = amplitude * sin(2πt / period + phase)` |
| `step` | `at`, `height` | `y = height`（`t >= at` 时，否则 0） |
| `gaussian_bump` | `center`, `width`, `height` | `y = height * exp(-((t - center)²) / (2 * width²))` |
| `exp_decay` | `amplitude`, `decay` | `y = amplitude * exp(-decay * t)` |
| `piecewise_linear` | `points`（`[t, y]` 列表） | 按时间线性插值，超出范围取端点值 |

基准值 `baseline(t) = Σ weight_i * component_i(t)`。组件权重可以为负数，用于抵消某个分量，这一点在多周期叠加时有用。

默认配置给出一条"带线性上升趋势的周期波动"，接近常见传感器读数：`linear(slope=0.02)` + `sine(amplitude=5, period=120)` + `constant(level=50)`。

### 4.3 噪声发生器

噪声在基准曲线之上叠加，配置分为噪声类型和噪声幅度两部分。

噪声类型：

| type | 参数 | 特点 |
| --- | --- | --- |
| `none` | - | 不叠加噪声，输出即基准曲线 |
| `gaussian` | `sigma` | 白噪声，最常用 |
| `uniform` | `bound` | 均匀分布，范围 `[-bound, bound]` |
| `student_t` | `df` | 厚尾，模拟偶发跳变 |
| `ar1` | `sigma`, `phi` | 一阶自相关噪声，模拟慢漂移，`phi` 取 0.5~0.95 |

噪声幅度由 `variance_range` 控制，含义是噪声标准差的取值范围：

- `variance_range = [sigma_min, sigma_max]`，默认 `[1.0, 2.0]`，两端相等时是恒定方差。
- 两端不等时，按 `variance_mode` 在时间上变化：`piecewise`（默认，等分若干段，每段标准差在区间内随机取值）或 `linear`（标准差从 `sigma_min` 线性过渡到 `sigma_max`）。
- `segments` 控制 `piecewise` 的分段数，默认 4。

这样既支持"噪声强度固定"，也支持"前段平稳后段抖动变大"这类场景，用来观察模型对异方差的敏感度。

### 4.4 数据质量扰动

可选的扰动，默认全部关闭，避免默认配置就掩盖模型本身的误差：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `missing_rate` | 随机置为缺失的比例 | 0 |
| `outlier_rate` | 随机异常点的比例 | 0 |
| `outlier_scale` | 异常点偏移量，按 `±k * sigma` 计算 | 5 |
| `quantization` | 数值量化步长 | 0（不量化） |

缺失用 `NaN` 表示并保留在原始输出里，是否插值由处理器的预处理决定；这样描述统计和模型看到的是同一份原始数据。

### 4.5 输出结构与可复现性

生成器输出一个对象，包含完整链路数据，便于前端分别画基准线和实测线：

```json
{
  "meta": {
    "sample_rate": 1.0,
    "dt": 1.0,
    "duration": 600,
    "count": 601,
    "seed": 42
  },
  "t": [0, 1, 2],
  "baseline": [55.0, 55.3, 55.6],
  "noise": [0.42, -0.18, 1.03],
  "y": [55.42, 55.12, 56.63]
}
```

随机性全部由 `numpy.random.default_rng(seed)` 派生的子流产生：基准曲线组件本身不含随机，噪声、分段方差、缺失位置、异常点位置依次从未重复的子流取样。这样增加或删除某个随机步骤不会改变其他步骤的结果。

### 4.6 参数定义表

生成器配置用 dataclass 定义并带默认值，字段与前端表单一一对应：

```python
@dataclass
class GeneratorConfig:
    sample_rate: float = 1.0
    duration: float = 600.0
    start_time: float = 0.0
    seed: int = 42
    components: list[ComponentConfig] = ...
    noise: NoiseConfig = ...
    disturbance: DisturbanceConfig = ...
```

组件、噪声、扰动的嵌套结构同上文表格。所有字段在 `/api/defaults` 中返回，前端不硬编码默认值，后端改默认值前端自动跟随。

## 5. 数据处理器

### 5.1 处理流程

输入是生成器输出的 `y` 序列，处理分五步：

1. 预处理：缺失值处理，得到干净序列。
2. 切分：选出最后一段作为测试段，测试段长度就是预测步数 `horizon`。
3. 周期检测：在训练段上做去趋势频谱粗定位，再用谐波拟合细化出小数周期；至少需要 2 个完整周期，关闭季节项时跳过。
4. 训练与预测：ARIMA 和 LSTM 各自在训练段上拟合，预测测试段，同时给出训练段的拟合值。
5. 汇总：对两个模型在测试段上算同一组指标，连同描述统计一起返回。

预测步数有两种给法，`horizon` 优先：

- 不填 `horizon`：`horizon = int(N * test_ratio)`，`test_ratio` 默认 0.2，601 个点时约 120 步。
- 填了 `horizon`：直接作为测试段长度，训练段为前 `N - horizon` 个点，`test_ratio` 不再参与切分。

```python
clean = preprocess(y)
horizon = cfg.horizon or int(len(clean) * cfg.test_ratio)
split = len(clean) - horizon
train, test = clean[:split], clean[split:]
period = detect_period(train) if cfg.seasonal else None
arima_result = run_arima(train, horizon=horizon, period=period)
lstm_result = run_lstm(train, horizon=horizon, config=lstm_config, period=period)
```

界面上的 `test_ratio` 和 `horizon` 同时保留，两者都填时按 `horizon` 执行，并在结果里回显实际使用的 `split_index` 和 `horizon`，避免误解。边界检查：`horizon` 至少为 `lookback + 1`，且不超过 `N - 30`，否则训练段太短无法建模，返回 400。

#### 预测数据链路

```text
生成器 y(t)
   │
   ├─ 预处理：缺失插值 ──────────────────────────► clean
   │
   ├─ 切分：前 N-H 点为训练段，后 H 点为测试段 ──► train / test
   │
   ├─ 周期检测（seasonal=true）：频谱粗定位 + 谐波拟合细化 ─► period
   │
   ├──────────────── ARIMA 分支 ────────────────┐
   │  period 存在？                             │
   │    是 → 趋势 + 谐波最小二乘，得到去季节序列        │
   │    否 → 直接使用训练段                      │
   │  候选阶数：                                 │
   │    auto=false → 只用固定 (p,d,q)            │
   │    auto=true  → 遍历 p×d×q 网格             │
   │  逐个拟合，跳过不收敛的阶数，比较 AIC         │
   │  取 AIC 最小且有限的模型                     │
   │  预测 H 步 + 95% 置信区间                    │
   │  还原趋势和季节 ──► fitted / forecast / conf_int
   └────────────────────────────────────────────┘
   │
   ├──────────────── LSTM 分支 ─────────────────┐
   │  有周期 → 去趋势 + 附加 sin/cos 周期特征      │
   │  用训练段均值/方差做 z-score                 │
   │  构造滑窗，按时间顺序切出训练/验证            │
   │  训练（验证损失不降则提前停止）               │
   │  递归外推 H 步，还原趋势 ──► fitted / forecast
   └────────────────────────────────────────────┘
   │
   ├─ 指标：fit_metrics(train, fitted)
   │        metrics(test, forecast)
   │
   └─ 响应：series、test_actual、arima、lstm、
            seasonal_period、stats、logs
```

AIC 只出现在 ARIMA 分支的 auto 定阶内部：它是候选阶数的评分，不是一份随时间流动的数据，所以不会作为独立阶段出现在链路或运行日志里。默认 `auto=false` 时只拟合一个固定阶数，不存在 AIC 比较，响应里的 `aic` 仅作参考；勾选「自动定阶」后才会遍历候选阶数并按 AIC 取最小。运行日志的 ARIMA 一行会同时给出选中的阶数和最终 AIC。

### 5.2 预处理

- 缺失值：线性插值，序列首尾的缺失用最近的有效值填充。插值前记录缺失数量并在响应中返回。
- 标准化：只对 LSTM 使用，用训练段的均值和标准差做 z-score，测试段的变换复用训练段统计量，避免信息泄漏。ARIMA 不做标准化，差分由模型自身的 `d` 处理。
- 不剔除异常点：异常保持原样，异常点对两个模型的影响正是需要观察的现象。

### 5.3 ARIMA 分支

用 `statsmodels.tsa.arima.model.ARIMA`，不使用 pmdarima（Python 3.13 的轮子支持不稳定），定阶自己枚举：

- 用户可选手动阶数 `(p, d, q)`，也可以选 `auto`；默认使用手动阶数 `(2, 1, 1)`，便于固定模型横向对比。
- `auto` 时在 `p ∈ [0, p_max]`、`q ∈ [0, q_max]`、`d ∈ [0, d_max]` 上遍历，默认上限为 `p_max = 2`、`q_max = 2`、`d_max = 1`，按 AIC 取最优，跳过不收敛的组合。
- AIC（Akaike Information Criterion，赤池信息准则）的计算式为 `AIC = 2k - 2 ln L`：`k` 是模型估计的参数个数（含误差方差），`L` 是极大似然值。第一项惩罚复杂度，第二项奖励拟合优度，数值越小越好，只能在同一份数据上比较不同阶数。它衡量的是样本内拟合与复杂度的折中，不等价于预测精度：本项目中 `d = 2` 常常 AIC 更低，但长步长预测反而更差，所以定阶结果仍要结合预测评估指标一起看。
- 季节项由「线性趋势 + 谐波回归」实现：在训练段上同时拟合线性趋势和基频、二次谐波的 `sin/cos` 项，从序列中减去后对残差拟合 ARIMA；预测时按未来时刻解析式还原趋势与季节。
- 周期检测分两步：先用去趋势频谱找到主峰，粗周期只能是 `n/k`，直接取整会带来随数据长度变化的量化误差（4 个周期时相邻候选为 108 与 132，真实 120 取不到）；因此在主峰附近以谐波拟合残差平方和为目标搜索小数周期，得到 120 附近的精确值。周期至少覆盖 2 个完整周期，短于 2 个周期或主周期长于 `n/2` 时不启用季节项。
- 没有直接使用 SARIMA 的 `seasonal_order`：大周期下状态空间维度高、拟合慢，而且季节滞后只能取整数；具体取舍见下节。
- 周期检测与轮廓拟合的完整推导、参数边界和验证数据见 [seasonal-profile.md](seasonal-profile.md)。
- 输出：
  - `fitted`：训练段的一步向前拟合值（已还原趋势与季节）。
  - `forecast`：测试段长度的预测（已还原趋势与季节）。
  - `conf_int`：95% 置信区间上下界，对应前端阴影带；季节项与趋势按点位移到区间上。
  - `order`、`seasonal_period`、`aic`、`bic`：实际选中的阶数、季节周期和信息准则。

关于 `d` 的提醒：趋势性明显的合成序列通常 `d = 1` 合适；完全平稳的正弦加噪声序列 `d = 0` 更好。`d = 2` 虽然能更好地拟合训练段，但二阶差分对末端噪声非常敏感，长步长外推时斜率误差会被放大，预测可能退化成快速发散的直线。默认数据上按 3 个种子对比，`d = 2` 的预测 MAE 明显劣于 `d = 1`，而 AIC 反而偏好 `d = 2`，因此默认把 `d_max` 限制为 1；需要时仍可在界面手动调到 2。`auto` 模式用 AIC 选择，有时会偏向更复杂的模型，因此界面上保留手动指定阶数的入口。

#### SARIMA 的适用场景与取舍

**SARIMA 与 ARIMA 的区别。** SARIMA 写作 `(p,d,q)(P,D,Q)_s`，在普通 ARIMA 的基础上多了三样东西：

- 季节差分 `D`，通常取 1，即用 `y_t - y_{t-s}` 消除以 `s` 为步长的季节单位根；
- 滞后 `s, 2s, ...` 上的季节自回归项 `P`；
- 滞后 `s, 2s, ...` 上的季节滑动平均项 `Q`。

普通 ARIMA 的 AR/MA 只描述相邻点之间的相关；SARIMA 把"上一个周期同一相位"也纳入模型，因此季节性是作为随机结构被估计出来的，而不是先算一条轮廓再减去。

**SARIMA 更适合的数据与任务：**

| 条件 | 说明 |
| --- | --- |
| 周期固定且为整数 | 季节滞后 `s` 必须是整数，典型是月度 `s=12`、季度 `s=4`、周 `s=7`、小时负荷 `s=24`、日 `s=365` |
| 季节性具有随机性 | 季节形态本身会逐年/逐周漂移，季节 AR/MA 系数能刻画出"季节模式随周期演变"的随机成分 |
| 数据足够长 | 要可靠估计滞后 `s` 上的多项式，通常需要至少 3～4 个完整周期，越多越稳 |
| 周期相对样本量较小 | `s` 不大时状态空间维度可控；`s` 越大，滤波与似然计算越慢、内存越高 |
| 需要模型自带的统计推断 | 需要严格的预测区间、参数显著性、残差诊断，且可以接受离线或批量运行 |
| 经典季节数据 | 月度销量、季度 GDP、周客流、小时电力负荷这类"周期长度固定、季节形态稳定"的序列 |

**在本项目中不启用 SARIMA 的原因：**

1. **周期尺度大。** 默认数据的周期约 120 个采样点，训练段 480 点上下，`s=120` 会让状态空间维度按 `s` 增长，单次拟合接近 40 秒，与"两个模型同时跑、界面 60 秒超时"的交互目标冲突。
2. **只支持整数周期。** 检测出的小数周期（如 119.47）无法直接使用，取整后又会回到相位漂移问题；而谐波回归可以直接把 119.47 代入基函数。
3. **可用周期数偏少。** 默认只有 4 个周期，短数据时 2 个周期。季节 AR/MA 在周期数不足时参数不可靠，季节差分还会进一步缩短有效样本。
4. **形状约束不同。** SARIMA 假设季节形态按加法（或取对数后按加法）稳定重复；对尖峰、占空比不均、振幅缓慢变化、多个周期叠加的情形，需要额外加傅里叶外生项（SARIMAX）、TBATS 或分解方法。
5. **定阶空间膨胀。** 若把 `(P,D,Q)` 也纳入 `auto` 搜索，候选组合数翻倍以上，收敛失败与 AIC 不可比（季节差分后似然尺度变化）的问题都会出现。

**当前方案与 SARIMA 的关系。** "线性趋势 + 谐波回归，再对残差拟合 ARIMA"本质上属于**带 ARIMA 误差的回归**（SARIMAX 加傅里叶外生项的特例）：确定性季节由谐波项表达，短期随机相关由 ARIMA 表达。相比 SARIMA 它的优势是支持小数周期、计算量与 `s` 基本无关、轮廓系数可直接检查和解释；代价是季节部分被当作固定形态，无法表达"季节模式本身在随机演化"。

**什么时候应该换成 SARIMA：** 当 `s` 较小（如 `s ≤ 24`）、序列覆盖足够多周期、并且残差诊断显示滞后 `s` 处仍有显著自相关（说明确定性轮廓没吸收干净）时，SARIMA 往往更合适。若后续要支持这类场景，可以增加一个可选分支：仅当 `s` 为整数、`s ≤ 24` 且 `n/s ≥ 4` 时允许 `(P,D,Q)_s`，并在界面提示耗时；当前版本不实现，默认仍用谐波加 ARIMA。

### 5.4 LSTM 分支

PyTorch 实现，不做序列生成，只做单步预测加递归外推。

网络结构（开启季节项时输入维度为 3）：

```
输入 (batch, lookback, 1 或 3)
  → LSTM(input_size=1 或 3, hidden_size=64, num_layers=2, dropout=0.1)
  → 取最后时刻隐状态
  → Linear(64, 1)
  → 输出 (batch, 1)
```

训练配置：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `lookback` | 30 | 用过去多少个点预测下一个点 |
| `hidden_size` | 64 | 隐层维度 |
| `num_layers` | 2 | LSTM 层数 |
| `epochs` | 100 | 最大训练轮数 |
| `batch_size` | 32 | 批大小 |
| `lr` | 0.01 | Adam 学习率 |
| `patience` | 10 | 验证损失连续不下降的容忍轮数，触发提前停止 |
| `train_ratio` | 0.8 | 训练段内部再切出的训练/验证比例，按时间顺序切分，不打乱 |

训练与预测细节：

- 损失函数 MSELoss，优化器 Adam，固定 `torch.manual_seed(seed)` 保证可复现。
- 设备优先使用 MPS（Apple Silicon），不可用时回落 CPU。
- 开启季节项且检测到周期时，先用训练段拟合线性趋势并去掉，再为每个时刻附加 `sin(2πt/P)`、`cos(2πt/P)` 两个周期特征（`P` 为小数周期）；预测时按未来时刻继续生成这两个特征，最后把趋势加回。这样网络既能外推趋势，也能跟随周期相位，而不是收敛到常数。
- 推理时先把训练段最后 `lookback` 个点作为输入窗口，预测下一步，把预测值追加进窗口继续预测，直到覆盖测试段长度。
- 输出与 ARIMA 对齐：`fitted` 为训练段逐点预测，`forecast` 为测试段递归预测，`loss_curve` 为训练/验证损失随轮次的变化，便于前端展示是否过拟合。

小样本风险：几百个点的序列上，LSTM 容易在训练段上过拟合。默认用两层小网络加 dropout 和提前停止控制，界面允许把 `hidden_size`、`num_layers`、`epochs` 调小。

### 5.5 评价指标

两个模型使用同一个指标函数，分别在两段上计算：

- 拟合评估：训练段上，一步向前拟合值 `fitted` 与训练实测值对比。
- 预测评估：测试段上，预测值 `forecast` 与测试实测值对比。

| 指标 | 公式 | 用途 |
| --- | --- | --- |
| MAE | `mean(|y - ŷ|)` | 平均绝对误差，量纲与序列一致 |
| RMSE | `sqrt(mean((y - ŷ)²))` | 对大误差更敏感 |
| MAPE | `mean(|y - ŷ| / |y|) * 100%` | 相对误差，`y` 接近 0 时跳过该点 |
| R² | `1 - SS_res / SS_tot` | 拟合优度，可能为负 |
| 耗时 | 训练加预测的墙钟时间 | 反映两种方法的计算成本 |

两阶段指标的用途、解读方式和逐点差异见 5.6。

描述统计单独对整条序列计算，不区分模型：样本数、缺失数、均值、标准差、最小值、25/50/75 分位数、最大值、偏度、峰度、ADF 检验的 p 值。ADF 用来提示序列是否平稳，帮助解释 ARIMA 定阶结果。

### 5.6 拟合评估与预测评估指标说明

拟合评估和预测评估回答的是两个不同问题，不能互相替代：

| 维度 | 拟合评估 | 预测评估 |
| --- | --- | --- |
| 对比数据 | 训练段实测值 vs 一步向前拟合值 `fitted` | 测试段实测值 `test_actual` vs 多步预测值 `forecast` |
| 回答的问题 | 模型是否学到了训练段里的趋势、周期和噪声结构 | 模型能否把学到的结构外推到未来 |
| 典型期望 | MAE/RMSE 小、R² 接近 1 | 允许比拟合差，但不应出现量级上的劣化 |
| 常见陷阱 | 高 R² 可能只是记住了噪声，尤其 LSTM | 步长越长误差累积越明显，ARIMA 置信区间同步变宽 |

计算口径：

- 两个阶段共用同一个指标函数 `forecast_metrics(actual, predicted)`，保证量纲和公式一致。
- 拟合评估用 `actual = train`、`predicted = fitted`。ARIMA 的 `fitted` 是训练段逐点的一步向前拟合值；LSTM 的前 `lookback` 个点没有拟合值，参与计算时自动跳过。
- 预测评估用 `actual = test_actual`、`predicted = forecast`。ARIMA 为直接多步预测，LSTM 为递归外推。
- 计算前按点配对剔除缺失值和非有限值；MAPE 只统计 `|y| > 1e-9` 的点；R² 的分母 `SS_tot` 使用当前段实测值的均值。

指标解读：

- MAE、RMSE 与序列同量纲，越小越好；RMSE 恒大于等于 MAE，两者差距越大说明存在个别大误差。
- MAPE 是相对误差，便于跨序列比较，但实测值接近 0 时不稳定，因此会跳过这些点。
- R² 最大为 1；等于 0 相当于始终用该段均值预测；为负说明模型还不如直接用均值。
- 拟合指标好而预测指标差是时序任务的常见现象：ARIMA 在 `d = 2` 时训练段拟合较贴近，但长步长外推会让二阶差分迅速衰减，预测退化为近似直线；LSTM 递归外推也会把预测拉回训练段均值附近。

逐点差异：

- 接口额外返回 `test_actual`，前端「预测与实测差异」表按步列出实测值、两个模型的预测值和误差（预测 − 实测）。
- 误差正负分别表示高估和低估，可以直观看出误差是随步数累积，还是在某个区间出现系统性偏移。
- 汇总指标（MAE/RMSE）判断整体好坏，逐点差异用于定位问题出现在哪一段、哪个方向。

### 5.7 保证两种模型可比

- 同一份 `y`，同一个切分点，测试段完全一致。
- 两边的超参数都不针对当前序列做人工调优，使用界面上的统一默认值，除非用户主动修改。
- ARIMA 的 `auto` 定阶和 LSTM 的提前停止都属于模型内部选择，允许存在，但要在响应里返回实际使用的阶数和训练轮数，避免"看起来一样其实不一样"。
- 指标计算前不做额外平滑，异常点照常计入。

## 6. WebUI 与服务接口

### 6.1 页面结构

单页布局，左侧参数区、右侧结果区，宽度不足时上下堆叠：

```
┌─────────────────────────────────────────────────────┐
│ 标题 │ 生成数据 │ 运行预测 │ 重置                     │
├───────────────┬─────────────────────────────────────┤
│ 参数面板       │ 图 1：原始序列 + 基准曲线 + 分界虚线   │
│  采样与时长    │ 图 2：测试段实际值 + ARIMA 预测       │
│  基准曲线组件  │        + LSTM 预测 + ARIMA 置信带     │
│  噪声          │ 运行日志：步骤、时间、耗时             │
│  扰动          │ 指标卡：ARIMA vs LSTM（MAE/RMSE/…）   │
│  模型参数      │ 描述统计表                            │
│                │ LSTM 损失曲线（折叠）                  │
└───────────────┴─────────────────────────────────────┘
```

交互约定：

- 点"生成数据"只调用 `/api/generate`，刷新图 1 和描述统计。
- 点"运行预测"调用 `/api/forecast`，后端重新生成同一条序列后跑两个模型，一次返回全部结果。
- 计算中按钮置灰并显示进度文字，LSTM 训练较慢时不阻塞页面渲染。
- 图表使用 ECharts，训练段与测试段用不同透明度区分，预测起点画一条竖向虚线，默认开启框选缩放。
- 结果区提供"导出 CSV"和"导出图片"两个按钮。CSV 由前端把响应中的 `t`、`y`、`baseline`、两个模型的 `forecast`、`conf_int` 拼成一张表，列名为 `t,y,baseline,arima_forecast,arima_lower,arima_upper,lstm_forecast`；图片用 ECharts 的 `getDataURL` 导出 PNG，背景白色，宽高跟随当前图表。

### 6.2 接口定义

```text
GET  /api/defaults
  → { generator: {...}, forecast: {...}, specs: { baseline: {...}, noise: {...} } }

POST /api/generate
  body: { generator: GeneratorConfig }
  → { series: {...}, stats: {...}, logs: [...] }

POST /api/forecast
  body: { generator: GeneratorConfig, forecast: ForecastConfig }
  → {
      series: {...},
      split_index: 481,
      horizon: 120,
      seasonal_period: 119.7,
      test_actual: [...],
      arima: { order, seasonal_period, aic, bic, fitted, forecast, conf_int, fit_metrics, metrics, elapsed_ms },
      lstm:  { lookback, device, epochs_run, seasonal_period, fitted, forecast, loss_curve, fit_metrics, metrics, elapsed_ms },
      stats: {...},
      logs: [...],
      total_ms: 2002.3
    }
```

`logs` 的每一项是 `{ stage, message, time, elapsed_ms }`，stage 依次为 generate、preprocess、split、seasonal、arima、lstm、metrics、describe、done，前端按顺序渲染成运行日志卡。
```

约定：

- 请求体字段全部可选，缺省时用后端默认值补全，便于前端只提交改过的参数。
- 参数校验失败返回 400，结构为 `{error: {field, message}}`，前端定位到具体输入框。
- 计算异常返回 500 并带 `error.message`，ARIMA 不收敛这类可预期问题返回 200，在 `arima.error` 中说明，LSTM 结果照常返回。
- 请求设置 60 秒超时，超过后前端提示缩短时长或降低训练轮数。

### 6.3 参数面板

参数按四组折叠，默认展开发生器组：

1. 采样与时长：`sample_rate`、`duration`、`start_time`、`seed`，旁边实时显示 `dt`、样本数。
2. 基准曲线：组件列表，每条可选类型并显示对应参数字段，支持添加、删除、调整权重。
3. 噪声与扰动：噪声类型、`variance_range`、`variance_mode`、`segments`，扰动项默认收起。
4. 模型参数：`test_ratio`、`horizon`（留空表示用 `test_ratio` 推导）、`seasonal` 季节项开关、ARIMA 的 `auto` 开关与 `(p,d,q)` 上下限、LSTM 的 `lookback`、`hidden_size`、`epochs`、`lr`。

数值输入统一做范围校验，例如 `sample_rate` 限制在 0.01~1000，`test_ratio` 限制在 0.05~0.5，`horizon` 填值时按 5.1 的边界规则校验。

## 7. 技术选型与环境

| 层 | 选型 | 理由 |
| --- | --- | --- |
| Web 服务 | Tornado 6.5 | 环境已安装，单进程异步，托管静态资源方便 |
| 前端 | Vue3 + Vite + ECharts | 组件化表单，ECharts 适合多序列叠加与置信带 |
| LSTM | PyTorch | Python 3.13 支持好，训练循环可控，可固定种子 |
| ARIMA | statsmodels | 标准实现，提供置信区间和信息准则 |
| 数值 | numpy / pandas | 数据整理与统计 |

当前环境：macOS，Python 3.13.5（miniconda），Node 24。需要新增的依赖是 `statsmodels`、`torch`、`scipy`（statsmodels 依赖）。安装命令：

```bash
python3 -m pip install statsmodels torch
cd web && npm install
```

`pmdarima` 不使用；前端构建产物放在 `web/dist`，由 Tornado 的静态文件处理器直接托管，开发时可用 Vite 的代理指向 Tornado 端口。

启动方式（Makefile 提供后台启停）：

```bash
make install        # 安装后端与前端依赖
make start          # 构建前端并后台启动后端，访问 http://127.0.0.1:8888
make dev            # 后端 + Vite 热更新，访问 http://127.0.0.1:5173
make stop           # 停止后端与前端
make status         # 查看运行状态
make backend-log    # 跟踪后端日志
make web-log        # 跟踪前端日志
```

PID 与日志放在 `.run/` 目录，端口可用 `PORT`、`WEB_PORT` 覆盖，例如 `make dev PORT=9000`。Python 解释器默认取当前终端里的 `python3`，启动时会打印实际路径；需要指定时用 `make start PYTHON=/path/to/python`。

设备选择：启动日志会打印 LSTM 使用的设备，Apple Silicon 上走 MPS，否则用 CPU。默认参数下 ARIMA 约 0.6 秒，LSTM 首次约 4 秒、之后 1 秒左右。

## 8. 目录结构

```text
arima_lstm/
├── app/
│   ├── generator/
│   │   ├── config.py        # GeneratorConfig 及各子配置 dataclass
│   │   ├── baseline.py      # 基准曲线组件注册表
│   │   ├── noise.py         # 噪声类型与方差调度
│   │   └── sampler.py       # 时间轴、扰动、组装输出
│   ├── processor/
│   │   ├── preprocess.py    # 缺失插值、切分、标准化
│   │   ├── arima_model.py   # 定阶、拟合、预测
│   │   ├── lstm_model.py    # 网络、训练、递归预测
│   │   ├── metrics.py       # 指标与描述统计
│   │   ├── seasonality.py   # 主周期检测
│   │   └── pipeline.py      # 串联生成与两个模型
│   ├── server/
│   │   ├── handlers.py      # generate / forecast / defaults
│   │   └── app.py           # Tornado 应用与静态文件
│   └── schemas.py           # JSON 序列化与参数校验
├── web/
│   ├── src/
│   │   ├── App.vue          # 页面状态、图表配置、CSV 与图片导出
│   │   ├── api.js
│   │   ├── style.css
│   │   └── components/
│   │       ├── ParamForm.vue
│   │       └── EChart.vue
│   ├── dist/                # 构建产物
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── docs/
│   └── technical-background.md
├── requirements.txt
└── run.py                   # 启动入口
```

## 9. 配置与扩展点

- 新增基准曲线类型：在 `baseline.py` 的注册表加一个函数，函数签名统一为 `(t: np.ndarray, params: dict) -> np.ndarray`，前端类型下拉从注册表读取。
- 新增噪声类型：在 `noise.py` 加生成函数并登记，`variance_range` 的调度逻辑复用，不需要改调用方。
- 调整默认参数：只改 `config.py` 的 dataclass 默认值，前端通过 `/api/defaults` 自动同步。
- 接入真实数据：`pipeline.py` 的入口只依赖 `y` 数组与 `t` 数组，替换数据入口即可复用两个模型。
- 增加第三个模型：实现 `fit(train) -> fitted` 与 `forecast(horizon)` 两个方法，在 pipeline 里并行汇聚指标。

## 10. 风险与已确认决策

已知风险：

- 依赖体积：`torch` 在 macOS 上约数百 MB，首次安装耗时较长。
- ARIMA 稳定性：短序列或接近非平稳的序列可能出现不收敛，需要降级处理并在界面提示。
- LSTM 过拟合：小样本下验证损失可能很早就开始上升，提前停止能缓解但不能消除。
- 计算时长：序列拉长到上万点时，ARIMA 网格搜索和 LSTM 训练都会明显变慢，接口超时需要前端给出明确提示。
- 前端构建：Vue3 使用 Vite，运行前需要 `npm install && npm run build`，否则 `/` 没有页面。

已确认决策：

1. 预测步数同时支持 `test_ratio` 和 `horizon`，两者都填时 `horizon` 优先，结果回显实际切分点。
2. ARIMA 与 LSTM 支持自动季节项：用频谱粗定位加谐波拟合细化得到小数周期，ARIMA 采用趋势加谐波最小二乘，LSTM 采用去趋势加 sin/cos 周期特征；不直接使用 `seasonal_order`，避免大周期状态空间拟合过慢。
3. 结果支持导出 CSV 和图表 PNG，CSV 由前端从接口响应拼装，不新增后端导出接口。
4. 图表保留 ECharts 默认的框选缩放，不做多图联动。

以上四项确认后再进入编码阶段。
