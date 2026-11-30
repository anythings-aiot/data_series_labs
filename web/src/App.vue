<template>
  <div class="app">
    <header class="topbar">
      <div class="brand">
        <h1>时序预测实验台</h1>
        <p class="subtitle">合成数据或 CSV 导入 + ARIMA / LSTM 对比</p>
      </div>
      <div class="actions">
        <button :disabled="busy || !canRun" @click="runGenerate">
          {{ source === "csv" ? "载入数据" : "生成数据" }}
        </button>
        <button class="primary" :disabled="busy || !canRun" @click="runForecast">
          {{ busy ? "计算中…" : "运行预测" }}
        </button>
        <button :disabled="busy" @click="resetAll">恢复默认</button>
        <button :disabled="!series" @click="exportCsv">导出 CSV</button>
      </div>
    </header>

    <p v-if="status.text" class="status" :class="status.type">{{ status.text }}</p>

    <main v-if="ready" class="layout">
      <div class="panel">
        <section class="card">
          <h2>数据来源</h2>
          <div class="segmented">
            <button
              type="button"
              :class="{ active: source === 'generator' }"
              :disabled="busy"
              @click="setSource('generator')"
            >
              合成数据
            </button>
            <button
              type="button"
              :class="{ active: source === 'csv' }"
              :disabled="busy"
              @click="setSource('csv')"
            >
              导入 CSV
            </button>
          </div>
        </section>
        <CsvImport v-if="source === 'csv'" ref="csvImport" @change="onCsvChange" />
        <ParamForm :form="form" :specs="specs" :mode="source" />
      </div>

      <section class="results">
        <div class="card chart-card">
          <div class="card-head">
            <h3>{{ source === "csv" ? "导入序列" : "原始序列与基准曲线" }}</h3>
            <button class="ghost" :disabled="!overviewOption" @click="downloadChart('overview')">导出图片</button>
          </div>
          <EChart v-if="overviewOption" ref="overviewChart" :option="overviewOption" height="300px" />
          <p v-else class="empty">
            {{ source === "csv" ? "选择 CSV 文件并点击「载入数据」查看曲线" : "点击「生成数据」查看曲线" }}
          </p>
        </div>

        <div class="card chart-card">
          <div class="card-head">
            <h3>预测对比</h3>
            <button class="ghost" :disabled="!forecastOption" @click="downloadChart('forecast')">导出图片</button>
          </div>
          <EChart v-if="forecastOption" ref="forecastChart" :option="forecastOption" height="340px" />
          <p v-else class="empty">点击「运行预测」，两个模型会分别给出拟合与预测曲线</p>
        </div>

        <div class="card">
          <div class="card-head">
            <h3>运行日志</h3>
            <span class="hint">{{ logs.length ? `${logs.length} 条记录` : "等待运行" }}</span>
          </div>
          <div v-if="logs.length" class="log-list">
            <div v-for="(item, index) in logs" :key="index" class="log-line">
              <span class="log-time mono">{{ item.time }}</span>
              <span class="log-stage" :data-stage="item.stage">{{ stageLabel(item.stage) }}</span>
              <span class="log-message">{{ item.message }}</span>
              <span class="log-elapsed mono">{{ item.elapsed_ms == null ? "" : `${item.elapsed_ms} ms` }}</span>
            </div>
          </div>
          <p v-else class="empty">运行「生成数据」或「运行预测」后显示步骤与耗时</p>
        </div>

        <div class="card">
          <div class="card-head">
            <h3>指标对比</h3>
            <span class="hint">训练段 {{ result?.split_index ?? 0 }} 步 / 测试段 {{ result?.horizon ?? 0 }} 步{{ result?.extra_horizon ? ` / 外推 ${result.extra_horizon} 步` : "" }}{{ result?.seasonal_period ? ` / 周期 ${result.seasonal_period}` : "" }}</span>
          </div>
          <template v-if="result">
            <div class="metric-block">
              <h4>拟合评估 <span class="hint">训练段：一步向前拟合值 vs {{ seriesName }}</span></h4>
              <table>
                <thead>
                  <tr>
                    <th>模型</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MAPE</th>
                    <th>R²</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in fitRows" :key="row.name">
                    <td>{{ row.name }}</td>
                    <td class="mono">{{ fmt(row.mae) }}</td>
                    <td class="mono">{{ fmt(row.rmse) }}</td>
                    <td class="mono">{{ row.mape == null ? "—" : fmt(row.mape) + "%" }}</td>
                    <td class="mono">{{ fmt(row.r2) }}</td>
                    <td>{{ row.note }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div class="metric-block">
              <h4>预测评估 <span class="hint">测试段：预测值 vs {{ seriesName }}</span></h4>
              <table>
                <thead>
                  <tr>
                    <th>模型</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MAPE</th>
                    <th>R²</th>
                    <th>耗时</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in forecastRows" :key="row.name">
                    <td>{{ row.name }}</td>
                    <td class="mono">{{ fmt(row.mae) }}</td>
                    <td class="mono">{{ fmt(row.rmse) }}</td>
                    <td class="mono">{{ row.mape == null ? "—" : fmt(row.mape) + "%" }}</td>
                    <td class="mono">{{ fmt(row.r2) }}</td>
                    <td class="mono">{{ row.elapsed }}</td>
                    <td>{{ row.note }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </template>
          <p v-else class="empty">运行预测后显示</p>
        </div>

        <div class="card">
          <div class="card-head">
            <h3>预测与{{ seriesName }}差异</h3>
            <span class="hint">测试段 {{ diffRows.length }} 步，误差 = 预测 − {{ seriesName }}</span>
          </div>
          <div v-if="diffRows.length" class="diff-table">
            <table>
              <thead>
                <tr>
                  <th>步</th>
                  <th>t</th>
                  <th>{{ seriesName }}</th>
                  <th>ARIMA 预测</th>
                  <th>ARIMA 误差</th>
                  <th>LSTM 预测</th>
                  <th>LSTM 误差</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in diffRows" :key="row.step">
                  <td class="mono">{{ row.step }}</td>
                  <td class="mono">{{ fmt(row.t, 1) }}</td>
                  <td class="mono">{{ fmt(row.actual) }}</td>
                  <td class="mono">{{ fmt(row.arima) }}</td>
                  <td class="mono">{{ signed(row.arimaDiff) }}</td>
                  <td class="mono">{{ fmt(row.lstm) }}</td>
                  <td class="mono">{{ signed(row.lstmDiff) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-else class="empty">运行预测后显示逐点差异</p>
        </div>

        <div class="card">
          <div class="card-head">
            <h3>数据描述</h3>
            <span class="hint">基于插值后的完整序列</span>
          </div>
          <div v-if="statRows.length" class="stats-grid">
            <div v-for="item in statRows" :key="item.label">
              <span>{{ item.label }}</span>
              <span class="mono">{{ item.value }}</span>
            </div>
          </div>
          <p v-else class="empty">生成数据后显示</p>
        </div>

        <div class="card chart-card">
          <div class="card-head">
            <h3>LSTM 损失曲线</h3>
            <button class="ghost" :disabled="!lossOption" @click="downloadChart('loss')">导出图片</button>
          </div>
          <EChart v-if="lossOption" ref="lossChart" :option="lossOption" height="240px" />
          <p v-else class="empty">运行预测后显示</p>
        </div>
      </section>
    </main>

    <p v-else class="empty">正在加载默认参数…</p>
  </div>
</template>

<script setup>
import { computed, onMounted, reactive, ref } from "vue";
import CsvImport from "./components/CsvImport.vue";
import EChart from "./components/EChart.vue";
import ParamForm from "./components/ParamForm.vue";
import { fetchDefaults, postForecast, postGenerate } from "./api";

const form = reactive({ generator: null, forecast: null });
const specs = ref({ baseline: {}, noise: {} });
const series = ref(null);
const stats = ref(null);
const result = ref(null);
const busy = ref(false);
const status = reactive({ text: "", type: "info" });
const logs = ref([]);
const source = ref("generator");
const csvMeta = ref(null);
const csvImport = ref(null);

const overviewChart = ref(null);
const forecastChart = ref(null);
const lossChart = ref(null);

const ready = computed(() => Boolean(form.generator && form.forecast));
const canRun = computed(() => ready.value && (source.value === "generator" || Boolean(csvMeta.value?.ready)));

function setStatus(text, type = "info") {
  status.text = text;
  status.type = type;
}

const STAGE_LABELS = {
  generate: "数据",
  preprocess: "预处理",
  split: "切分",
  seasonal: "季节",
  arima: "ARIMA",
  lstm: "LSTM",
  metrics: "指标",
  describe: "统计",
  done: "完成",
};

function stageLabel(stage) {
  return STAGE_LABELS[stage] || stage;
}

function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  if (typeof value === "number") {
    return Math.abs(value) >= 1000 ? value.toFixed(1) : value.toFixed(digits);
  }
  return String(value);
}

function yAxisLeft(values) {
  let maxAbs = 0;
  (values || []).forEach((value) => {
    const num = Math.abs(Number(value));
    if (Number.isFinite(num) && num > maxAbs) maxAbs = num;
  });
  const digits = String(Math.round(maxAbs)).length;
  const labelChars = digits + Math.floor((digits - 1) / 3);
  return Math.max(56, labelChars * 7 + 18);
}

function futureLabels(s, extra) {
  if (!extra) return [];
  const meta = s.meta || {};
  const dt = Number(meta.dt);
  const last = Number(s.t[s.t.length - 1]);
  const labels = [];
  if (meta.source !== "csv" && Number.isFinite(last) && Number.isFinite(dt) && dt > 0) {
    for (let step = 1; step <= extra; step += 1) {
      labels.push(String(Number((last + dt * step).toFixed(6))));
    }
  } else {
    for (let step = 1; step <= extra; step += 1) {
      labels.push(`未来${step}`);
    }
  }
  return labels;
}

async function loadDefaults() {
  const data = await fetchDefaults();
  form.generator = data.generator;
  form.forecast = data.forecast;
  specs.value = data.specs;
}

onMounted(async () => {
  try {
    await loadDefaults();
  } catch (error) {
    setStatus(error.message, "error");
  }
});

async function runGenerate() {
  if (!canRun.value || busy.value) return;
  busy.value = true;
  setStatus(source.value === "csv" ? "正在载入 CSV 数据…" : "正在生成数据…");
  try {
    const payload = source.value === "csv" ? csvImport.value?.payload() : { generator: form.generator };
    if (!payload) throw new Error("请先选择 CSV 文件并指定时间轴与数据字段");
    const data = await postGenerate(payload);
    series.value = data.series;
    stats.value = data.stats;
    result.value = null;
    logs.value = data.logs || [];
    const verb = source.value === "csv" ? "已载入" : "已生成";
    setStatus(`${verb} ${data.series.meta.count} 个样本`, "ok");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    busy.value = false;
  }
}

async function runForecast() {
  if (!canRun.value || busy.value) return;
  busy.value = true;
  setStatus("正在训练 ARIMA 与 LSTM，通常需要数秒…");
  try {
    const payload = source.value === "csv" ? csvImport.value?.payload() : { generator: form.generator };
    if (!payload) throw new Error("请先选择 CSV 文件并指定时间轴与数据字段");
    const data = await postForecast({ ...payload, forecast: form.forecast });
    series.value = data.series;
    stats.value = data.stats;
    result.value = data;
    logs.value = data.logs || [];
    const extraText = data.extra_horizon ? `，外推 ${data.extra_horizon} 步` : "";
    setStatus(`预测完成，测试段 ${data.horizon} 步${extraText}`, "ok");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    busy.value = false;
  }
}

function setSource(mode) {
  if (busy.value || source.value === mode) return;
  if (source.value === "csv") csvImport.value?.reset();
  source.value = mode;
  csvMeta.value = null;
  series.value = null;
  stats.value = null;
  result.value = null;
  logs.value = [];
  setStatus(mode === "csv" ? "请选择 CSV 文件并指定时间轴与数据字段" : "已切换到合成数据");
}

function onCsvChange(meta) {
  csvMeta.value = meta;
  if (meta.error) {
    setStatus(meta.error, "error");
  } else if (meta.ready) {
    setStatus(`已读取 ${meta.count} 行，请点击「载入数据」预览`, "ok");
  }
}

async function resetAll() {
  if (busy.value) return;
  try {
    await loadDefaults();
    csvImport.value?.reset();
    csvMeta.value = null;
    source.value = "generator";
    series.value = null;
    stats.value = null;
    result.value = null;
    logs.value = [];
    setStatus("已恢复默认参数");
  } catch (error) {
    setStatus(error.message, "error");
  }
}

function downloadChart(name) {
  const charts = { overview: overviewChart, forecast: forecastChart, loss: lossChart };
  const chart = charts[name]?.value;
  if (chart) chart.download(`${name}.png`);
}

function exportCsv() {
  if (!series.value) {
    setStatus("没有可导出的数据", "error");
    return;
  }
  const s = series.value;
  const r = result.value;
  const split = r ? r.split_index : -1;
  const extra = r ? Math.max(0, Number(r.extra_horizon) || 0) : 0;
  const future = futureLabels(s, extra);
  const total = s.t.length + extra;
  const pick = (arr, index) => (arr && index >= 0 && index < arr.length && arr[index] != null ? arr[index] : "");
  const lines = [["t", "y", "baseline", "arima_forecast", "arima_lower", "arima_upper", "lstm_forecast"].join(",")];
  for (let i = 0; i < total; i += 1) {
    const offset = i - split;
    const row = [
      i < s.t.length ? s.t[i] : future[i - s.t.length],
      pick(s.y, i),
      pick(s.baseline, i),
      pick(r?.arima?.forecast, offset),
      pick(r?.arima?.conf_int?.lower, offset),
      pick(r?.arima?.conf_int?.upper, offset),
      pick(r?.lstm?.forecast, offset),
    ];
    lines.push(row.join(","));
  }
  const blob = new Blob([`\ufeff${lines.join("\n")}`], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "forecast.csv";
  link.click();
  URL.revokeObjectURL(url);
}

const overviewOption = computed(() => {
  const s = series.value;
  if (!s) return null;
  const labels = s.t.map((value) => String(value));
  const hasBaseline = Array.isArray(s.baseline) && s.baseline.some((value) => value != null);
  const axisName = s.meta?.source === "csv" ? s.meta.time_label || "时间" : "t / s";
  const actualName = s.meta?.series_name || "实测值";
  const markLine = result.value
    ? {
        silent: true,
        symbol: "none",
        lineStyle: { color: "#b83232", type: "dashed", width: 1 },
        label: { formatter: "预测起点", position: "insideEndTop", color: "#b83232", fontSize: 11 },
        data: [{ xAxis: result.value.split_index }],
      }
    : undefined;
  const seriesList = [
    {
      name: actualName,
      type: "line",
      data: s.y,
      symbol: "circle",
      symbolSize: 4,
      lineStyle: { width: 1.2 },
      markLine,
    },
  ];
  if (hasBaseline) {
    seriesList.push({ name: "基准曲线", type: "line", data: s.baseline, symbol: "none", lineStyle: { width: 1, type: "dashed" } });
  }
  return {
    color: ["#2b6cb0", "#9aa5b1"],
    tooltip: { trigger: "axis" },
    legend: { data: hasBaseline ? [actualName, "基准曲线"] : [actualName], top: 0 },
    grid: { left: yAxisLeft(hasBaseline ? [...s.y, ...s.baseline] : s.y), right: 24, top: 36, bottom: 52 },
    xAxis: {
      type: "category",
      data: labels,
      boundaryGap: false,
      name: axisName,
      axisLabel: { interval: Math.max(0, Math.floor(labels.length / 10)) },
    },
    yAxis: { type: "value", scale: true },
    dataZoom: [
      { type: "inside" },
      { type: "slider", height: 18, bottom: 8 },
    ],
    series: seriesList,
  };
});

const forecastOption = computed(() => {
  const s = series.value;
  const r = result.value;
  if (!s || !r) return null;
  const count = s.t.length;
  const split = r.split_index;
  const extra = Math.max(0, Number(r.extra_horizon) || 0);
  const totalCount = count + extra;
  const labels = [...s.t.map((value) => String(value)), ...futureLabels(s, extra)];
  const axisName = s.meta?.source === "csv" ? s.meta.time_label || "时间" : "t / s";
  const actualName = s.meta?.series_name || "实测值";

  const padAt = (values, offset) => {
    const out = new Array(totalCount).fill(null);
    (values || []).forEach((value, index) => {
      const position = offset + index;
      if (position >= 0 && position < totalCount) out[position] = value;
    });
    return out;
  };

  const lower = new Array(totalCount).fill(null);
  const band = new Array(totalCount).fill(null);
  const ci = r.arima?.conf_int || {};
  (ci.lower || []).forEach((value, index) => {
    const position = split + index;
    const upper = ci.upper?.[index];
    if (position < totalCount && value != null && upper != null) {
      lower[position] = value;
      band[position] = Number((upper - value).toFixed(6));
    }
  });

  const axisValues = [
    ...s.y,
    ...(r.arima?.fitted || []),
    ...(r.lstm?.fitted || []),
    ...(r.arima?.forecast || []),
    ...(r.lstm?.forecast || []),
    ...(ci.lower || []),
    ...(ci.upper || []),
  ];

  return {
    color: ["#9aa5b1", "#e8a33d", "#d96c3f", "#2f855a", "#2b6cb0"],
    tooltip: { trigger: "axis" },
    legend: { top: 0, data: [actualName, "ARIMA 拟合", "LSTM 拟合", "ARIMA 预测", "LSTM 预测"] },
    grid: { left: yAxisLeft(axisValues), right: 30, top: 40, bottom: 52 },
    xAxis: {
      type: "category",
      data: labels,
      boundaryGap: false,
      name: axisName,
      axisLabel: { interval: Math.max(0, Math.floor(labels.length / 10)) },
    },
    yAxis: { type: "value", scale: true },
    dataZoom: [
      { type: "inside" },
      { type: "slider", height: 18, bottom: 8 },
    ],
    series: [
      {
        name: "ARIMA 区间下界",
        type: "line",
        stack: "ci",
        data: lower,
        symbol: "none",
        lineStyle: { opacity: 0 },
        silent: true,
        tooltip: { show: false },
        legendHoverLink: false,
      },
      {
        name: "ARIMA 区间",
        type: "line",
        stack: "ci",
        data: band,
        symbol: "none",
        lineStyle: { opacity: 0 },
        areaStyle: { color: "rgba(43, 108, 176, 0.18)" },
        silent: true,
        legendHoverLink: false,
      },
      {
        name: actualName,
        type: "line",
        data: s.y,
        symbol: "circle",
        symbolSize: 4,
        lineStyle: { width: 1.2 },
        markLine: {
          silent: true,
          symbol: "none",
          lineStyle: { color: "#b83232", type: "dashed", width: 1 },
          label: { formatter: "预测起点", position: "insideEndTop", color: "#b83232", fontSize: 11 },
          data: [{ xAxis: split }],
        },
      },
      { name: "ARIMA 拟合", type: "line", data: padAt(r.arima?.fitted, 0), symbol: "none", lineStyle: { width: 1, type: "dashed" } },
      { name: "LSTM 拟合", type: "line", data: padAt(r.lstm?.fitted, 0), symbol: "none", lineStyle: { width: 1, type: "dashed" } },
      { name: "ARIMA 预测", type: "line", data: padAt(r.arima?.forecast, split), symbol: "circle", symbolSize: 4, lineStyle: { width: 2 } },
      { name: "LSTM 预测", type: "line", data: padAt(r.lstm?.forecast, split), symbol: "circle", symbolSize: 4, lineStyle: { width: 2 } },
    ],
  };
});

const lossOption = computed(() => {
  const curve = result.value?.lstm?.loss_curve;
  if (!curve || !curve.length) return null;
  const lossValues = curve.flatMap((point) => [point.train_loss, point.val_loss]);
  return {
    color: ["#2b6cb0", "#d96c3f"],
    tooltip: { trigger: "axis" },
    legend: { data: ["训练损失", "验证损失"], top: 0 },
    grid: { left: yAxisLeft(lossValues), right: 24, top: 36, bottom: 32 },
    xAxis: { type: "category", data: curve.map((point) => String(point.epoch)), name: "轮次", boundaryGap: false },
    yAxis: { type: "value", scale: true, name: "MSE" },
    series: [
      { name: "训练损失", type: "line", data: curve.map((point) => point.train_loss), symbol: "none" },
      { name: "验证损失", type: "line", data: curve.map((point) => point.val_loss), symbol: "none", lineStyle: { type: "dashed" } },
    ],
  };
});

function signed(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const num = Number(value);
  const text = Math.abs(num) >= 1000 ? num.toFixed(1) : num.toFixed(digits);
  return num > 0 ? `+${text}` : text;
}

const seriesName = computed(() => series.value?.meta?.series_name || "实测值");

const seasonalNote = computed(() => {
  const period = result.value?.seasonal_period;
  return period ? `，季节 ${period}` : "";
});

const arimaNote = computed(() => {
  const arima = result.value?.arima;
  if (!arima) return "";
  return arima.order ? `ARIMA${arima.order.join(",")}${seasonalNote.value}` : arima.error || "拟合失败";
});

const lstmNote = computed(() => {
  const lstm = result.value?.lstm;
  if (!lstm) return "";
  return `${lstm.epochs_run} 轮 / 窗口 ${lstm.lookback}${seasonalNote.value}`;
});

const fitRows = computed(() => {
  const r = result.value;
  if (!r) return [];
  return [
    { name: "ARIMA", ...r.arima?.fit_metrics, note: arimaNote.value },
    { name: "LSTM", ...r.lstm?.fit_metrics, note: lstmNote.value },
  ];
});

const forecastRows = computed(() => {
  const r = result.value;
  if (!r) return [];
  return [
    {
      name: "ARIMA",
      ...r.arima?.metrics,
      elapsed: `${Math.round(r.arima.elapsed_ms)} ms`,
      note: arimaNote.value,
    },
    {
      name: "LSTM",
      ...r.lstm?.metrics,
      elapsed: `${Math.round(r.lstm.elapsed_ms)} ms`,
      note: lstmNote.value,
    },
  ];
});

const diffRows = computed(() => {
  const r = result.value;
  const s = series.value;
  if (!r || !s) return [];
  const actual = r.test_actual || s.y.slice(r.split_index, r.split_index + r.horizon);
  const rows = [];
  for (let i = 0; i < r.horizon; i += 1) {
    const a = actual[i];
    const arima = r.arima?.forecast?.[i];
    const lstm = r.lstm?.forecast?.[i];
    const finite = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
    rows.push({
      step: i + 1,
      t: s.t[r.split_index + i],
      actual: a,
      arima,
      arimaDiff: finite(a) && finite(arima) ? Number(arima) - Number(a) : null,
      lstm,
      lstmDiff: finite(a) && finite(lstm) ? Number(lstm) - Number(a) : null,
    });
  }
  return rows;
});

const statRows = computed(() => {
  const s = stats.value;
  if (!s) return [];
  return [
    { label: "样本数", value: String(s.count) },
    { label: "缺失数", value: String(s.missing) },
    { label: "均值", value: fmt(s.mean) },
    { label: "标准差", value: fmt(s.std) },
    { label: "最小值", value: fmt(s.min) },
    { label: "25% 分位", value: fmt(s.q25) },
    { label: "中位数", value: fmt(s.q50) },
    { label: "75% 分位", value: fmt(s.q75) },
    { label: "最大值", value: fmt(s.max) },
    { label: "偏度", value: fmt(s.skew) },
    { label: "峰度", value: fmt(s.kurtosis) },
    { label: "ADF p 值", value: s.adf_pvalue == null ? "—" : s.adf_pvalue.toExponential(2) },
  ];
});
</script>

<style scoped>
.app {
  max-width: 1440px;
  margin: 0 auto;
  padding: 20px 24px 40px;
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 16px;
}

.brand h1 {
  margin: 0;
  font-size: 20px;
  font-weight: 600;
}

.subtitle {
  margin: 4px 0 0;
  color: var(--muted);
  font-size: 13px;
}

.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.status {
  margin: 0 0 14px;
  padding: 8px 12px;
  border-radius: 8px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 13px;
}

.status.error {
  background: #fdecec;
  color: var(--danger);
}

.status.ok {
  background: #e9f5ee;
  color: var(--ok);
}

.layout {
  display: grid;
  grid-template-columns: 360px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}

.panel {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}

.segmented {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  margin-top: 10px;
}

.segmented button {
  padding: 7px 8px;
  background: #fbfcfd;
}

.segmented button.active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}

.results {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.log-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 260px;
  overflow: auto;
}

.log-line {
  display: grid;
  grid-template-columns: 92px 64px minmax(0, 1fr) 90px;
  gap: 10px;
  align-items: baseline;
  font-size: 12.5px;
  padding-bottom: 6px;
  border-bottom: 1px dashed var(--border);
}

.log-line:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.log-time {
  color: var(--muted);
}

.log-stage {
  justify-self: start;
  padding: 1px 6px;
  border-radius: 4px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 11px;
  white-space: nowrap;
}

.log-stage[data-stage="arima"] {
  background: #f0e9ff;
  color: #6b46c1;
}

.log-stage[data-stage="lstm"] {
  background: #fff1e6;
  color: #b7791f;
}

.log-stage[data-stage="done"] {
  background: #e9f5ee;
  color: var(--ok);
}

.log-message {
  word-break: break-word;
}

.log-elapsed {
  text-align: right;
  color: var(--muted);
}

.metric-block + .metric-block {
  margin-top: 16px;
}

.metric-block h4 {
  margin: 0 0 6px;
  font-size: 13px;
  font-weight: 600;
}

.metric-block h4 .hint {
  display: inline;
  margin: 0 0 0 6px;
  font-weight: 400;
}

.diff-table {
  max-height: 340px;
  overflow: auto;
}

.diff-table thead th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: var(--card);
}

@media (max-width: 1080px) {
  .layout {
    grid-template-columns: 1fr;
  }

  .log-line {
    grid-template-columns: 80px 56px minmax(0, 1fr) 76px;
    font-size: 12px;
  }
}
</style>
