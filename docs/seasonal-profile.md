# 周期轮廓与季节项技术方案

本文说明时序预测系统里"周期轮廓"的识别、拟合和外推方案，包括为什么放弃最初的相位均值做法、当前算法的每一步、参数边界与已知局限。

涉及代码：

- 周期检测与谐波基函数：[seasonality.py](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/seasonality.py)
- ARIMA 季节项：[arima_model.py](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/arima_model.py)
- LSTM 相位特征：[lstm_model.py](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/lstm_model.py)
- 流程编排：[pipeline.py](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/pipeline.py)

## 1. 问题背景

默认合成数据是"线性趋势 + 周期 120 的正弦 + 噪声"。早期实现先对训练段去趋势，再按 `index % period` 把同相位点取均值得到季节轮廓，然后对去季节序列拟合 ARIMA。

这套做法有两个隐患，实测会表现为"预测效果随数据时长和预测起始点在周期中的位置大幅波动"：

1. **周期估计被 FFT 频率格点量化。** 训练段长度为 `n` 时，`rfft` 只能分辨出 `n/k` 形式的频率，反推周期候选值为 `n/k`，四舍五入后取整。数据长度一变，候选集合就变，真实周期往往取不到。只有 4 个周期时，相邻候选是 108 和 132，真实 120 落在中间。
2. **周期误差会把轮廓"抹平"。** 相位均值假设每个相位标签对应相同的真实相位；周期偏 10% 时，各周期同一标签对应的真实相位持续漂移，均值相互抵消。对照实验中，真实振幅 5.0 的正弦，检测周期为 84 时轮廓振幅只剩 1.61。

此外原实现要求至少 3 个完整周期才启用季节项，数据只覆盖 1～2 个周期时直接退回非季节模型。

结论：问题不在"相位聚合"这一种轮廓表达方式本身，而在周期精度。方案据此改成"小数周期 + 谐波回归"。

## 2. 方案总览

```text
训练段 train
   │
   ├─ 周期检测
   │    去线性趋势 → rFFT 粗定位 → 谐波拟合细化 ──► period（float）
   │
   ├─ 季节分量拟合
   │    y(t) ≈ c0 + c1·t + a1·sin(2πt/P) + b1·cos(2πt/P)
   │                 + a2·sin(4πt/P) + b2·cos(4πt/P)
   │    最小二乘求系数 → 季节轮廓即基函数与系数的组合
   │
   ├─ ARIMA：train − 季节分量 → 拟合残差 → 预测 → 加回趋势与季节
   └─ LSTM ：线性去趋势 + 小数周期 sin/cos 相位特征 → 递归外推
```

周期轮廓不再存成"长度为 P 的数组"，而是存成 6 个系数。任意时刻 `t` 的季节值由同一组基函数解析计算，因此天然支持小数周期、非整数倍周期的数据长度，以及未来任意步长的外推。

## 3. 周期检测

### 3.1 粗定位：去趋势频谱

1. 对训练段 `x` 拟合线性趋势并减去，得到 `resid`。趋势不参与周期判断，避免低频斜率把 FFT 主峰推向低频。
2. 计算 `|rfft(resid)|`，按 `periods = 1 / freq` 转成周期轴。
3. 候选区间限制为 `[min_period, n / min_cycles]`：
   - `min_period = 4`，过短的"周期"没有工程意义；
   - `min_cycles = 2`，至少覆盖 2 个完整周期才承认检测结果。
4. 显著性门限：主峰幅度相对频谱中位数（不含直流）的比值需大于 `min_peak_ratio = 4.0`，否则视为没有显著周期。
5. 低频护栏：若全体频谱的主峰对应周期大于 `n / min_cycles`，说明真实周期长于当前数据能支撑的周期数，直接返回 `None`，不再把低频泄漏出来的能量误判成更短的周期。

第 5 条很重要。数据只有 1.3 个周期时，真实周期落在候选区间外，频谱会在区间边界堆出一个假峰；加了护栏后会正确判定"无法识别"，而不是给出一个边界值。

### 3.2 细化：小数周期搜索

粗定位给出的 `coarse` 仍然带有 `n/k` 的量化误差。细化以谐波拟合的残差平方和为目标，在 `coarse` 附近搜索小数周期：

```text
目标函数   SSE(P) = || x − X(P)·β(P) ||²
设计矩阵   X(P) = [1, t, sin(2πt/P), cos(2πt/P), sin(4πt/P), cos(4πt/P)]
```

步骤：

1. 搜索区间 `[max(min_period, 0.7·coarse), min(1.3·coarse, n/min_cycles)]`。±30% 的窗口足以覆盖最坏情况下的 FFT 量化误差（约 `1/(2k)`，k 为周期数）。
2. 第一轮在区间内均匀取 81 个点，每个点做一次最小二乘并计算 SSE。
3. 第二轮在最优点两侧各一个粗步长的范围内再取 61 个点，把精度压到约 0.05 个采样点。
4. 复查边界：细化结果必须仍满足 `period ≥ min_period` 且 `n / period ≥ min_cycles`，最后保留 2 位小数。

实现对应 [detect_period](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/seasonality.py#L64-L107) 与 [_refine_period](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/seasonality.py#L37-L61)。

单次检测约 140 次 6 列最小二乘，实测开销：600 点约 13 ms，10000 点约 92 ms，相对 ARIMA 拟合可以忽略。

## 4. 周期轮廓的数学形式

对训练段按下面模型做一次最小二乘：

```text
y(t) = c0 + c1·t
     + a1·sin(2πt/P) + b1·cos(2πt/P)
     + a2·sin(4πt/P) + b2·cos(4πt/P)
     + r(t)
```

- `c0 + c1·t` 是线性趋势；
- 一阶谐波（基频）承载主周期形态；
- 二阶谐波允许周期不是纯正弦，例如尖峰、占空比不均衡的方波状轮廓；
- `r(t)` 是去趋势去季节后的残差，交给 ARIMA / LSTM。

基函数与拟合函数分别是 [harmonic_design](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/seasonality.py#L6-L19) 和 [fit_harmonics](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/seasonality.py#L22-L27)。给定周期 `P` 后系数线性可解，无需迭代。

相比相位均值，这种表达有三个直接收益：

| 维度 | 相位均值 | 谐波回归 |
| --- | --- | --- |
| 周期精度 | 必须取整 | 支持小数周期 |
| 训练段长度 | 最好为 `P` 的整数倍 | 无要求，非整数倍也不产生阶跃 |
| 相位覆盖 | 每个相位至少要有样本 | 全局最小二乘，不依赖逐相位配对 |
| 未来外推 | 按 `t % P` 查表 | 解析式直接代入未来 `t` |
| 轮廓形态 | 离散数组，易受单点噪声影响 | 平滑基函数，二阶谐波补形状 |

## 5. ARIMA 集成

1. `period` 存在时，用 [fit_harmonics](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/arima_model.py#L38-L42) 拟合趋势与季节，得到去季节序列 `work`。
2. 在 `work` 上按候选阶数拟合 ARIMA，`d = 0` 时带常数项，`d > 0` 时不带；`auto` 模式按 AIC 选阶。
3. 还原：
   - `fitted = fitted_resid + X(train_t)·β`
   - `forecast = forecast_resid + X(future_t)·β`
   - `conf_int` 上下界同样加上季节偏移，阴影带跟随轮廓起伏。
4. ARIMA 自身只负责残差中的短期相关结构，不再承担周期外推，避免"用差分和 AR 项硬记周期"。

对应 [fit_arima](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/arima_model.py#L32-L116)。

## 6. LSTM 集成

LSTM 不显式减掉季节分量，而是把周期相位作为输入特征：

1. 训练段做线性去趋势，得到 `work`；
2. 用训练段均值/方差做 z-score；
3. 每个时间步的特征为 `[value, sin(2πt/P), cos(2πt/P)]`，`P` 使用检测出的小数周期；
4. 滑窗训练后递归外推，预测时按未来时刻继续生成相位特征，最后加回趋势。

实现见 [_seasonal_features](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/lstm_model.py#L39-L41) 和 [fit_lstm](file:///Volumes/data/projects/iot/data_series/arima_lstm/app/processor/lstm_model.py#L57-L206)。

由于相位用小数周期生成，长时间外推时不会积累系统性相位漂移；但 LSTM 只使用基频，不包含二阶谐波。若轮廓明显非正弦，可以同步扩展特征列，代价是输入维度与训练量增加。

## 7. 参数与边界

| 参数 | 位置 | 默认 | 作用 |
| --- | --- | --- | --- |
| `min_period` | `detect_period` | 4 | 允许的最短周期 |
| `min_cycles` | `detect_period` | 2 | 训练段至少覆盖的周期数 |
| `min_peak_ratio` | `detect_period` | 4.0 | 频谱主峰相对中位数的显著性门限 |
| 粗搜索点数 | `_refine_period` | 81 | 第一轮网格密度 |
| 细搜索点数 | `_refine_period` | 61 | 第二轮网格密度 |
| 搜索窗口 | `_refine_period` | ±30% | 覆盖 FFT 量化误差 |

行为约定：

- 未检测到显著周期，或数据不足 2 个周期：`period = None`，两个模型都退回非季节模式，运行日志写明"未检测到显著周期"。
- 主峰周期超过 `n / 2`：判定为数据不够长，返回 `None`。
- 周期检测异常不影响预测主流程：`detect_period` 内部只做数值判断，不会抛出业务异常。
- 关闭季节项（`seasonal = false`）时完全跳过检测。
- 检测失败但 ARIMA 拟合失败时，响应仍返回 200，`arima.error` 说明原因，LSTM 结果照常返回。

## 8. 验证

固定生成器其余参数、只改 `duration`，修复后结果：

| duration | 训练段长度 | 检测周期 | ARIMA 预测 MAE |
| --- | --- | --- | --- |
| 300 | 241 | 120.50 | 1.28 |
| 420 | 337 | 120.31 | 1.41 |
| 540 | 433 | 119.56 | 1.40 |
| 600 | 481 | 119.47 | 1.43 |
| 660 | 529 | 119.82 | 1.38 |
| 720 | 577 | 119.73 | 1.45 |
| 960 | 769 | 120.03 | 1.32 |

真实周期 120，检测值稳定在 119.5～120.5；MAE 在 1.3～1.5 之间，不再随数据时长和切分点相位跳变。

同一组对照实验（噪声标准差固定 1.0）中，修复前检测周期在 48/84/108/132 之间跳动，MAE 为 2.8～6.5；修复后 MAE 为 0.78～0.85。

## 9. 已知局限

- **只能表达单一主周期。** 多周期叠加时只拟合最强的那一个，其余周期留在残差里；需要时可扩展为多组谐波。
- **趋势只用线性项。** 指数增长、分段线性趋势会被残差吸收，长步长外推仍可能偏。趋势项可替换为分段线性或对数项。
- **强自相关噪声可能误触发。** AR(1) 噪声（`phi = 0.7`、`0.9`）在无周期成分时实测仍可能被检出 25.29、158.41 这类伪周期，这是原方案的遗留行为。若要收紧，可在细化后追加检验，例如比较季节分量方差占比，或对残差做 Ljung-Box 白噪声检验。
- **短数据的 LSTM 仍受样本量限制。** 2 个周期时滑动窗口太少，LSTM 的 MAE 明显高于 ARIMA；周期识别本身是准的，问题在训练样本数量。可考虑先减季节分量再建模，以降低学习难度。
- **长步长外推对周期误差敏感。** 相位漂移量约为 `horizon × ΔP / P`，周期误差 0.5 在数百步外推中仍会累积；当前 0.05 量级的搜索精度对默认规模足够，若预测步数进一步拉长，可再缩小网格步长。
