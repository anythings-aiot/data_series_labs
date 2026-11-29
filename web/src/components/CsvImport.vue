<template>
  <section class="card">
    <div class="card-head">
      <h2>CSV 数据</h2>
      <span v-if="fileName" class="hint inline">{{ fileName }}</span>
    </div>

    <input type="file" accept=".csv,text/csv" @change="onFile" />

    <p v-if="error" class="hint error">{{ error }}</p>

    <template v-if="header.length">
      <div class="field-grid column-select">
        <label>
          时间轴字段
          <select :value="timeIndex" @change="onTimeChange">
            <option v-for="column in columns" :key="`t-${column.index}`" :value="column.index">
              {{ column.name }}（{{ kindLabel(column.kind) }}）
            </option>
          </select>
        </label>
        <label>
          数据字段（浮点）
          <select :value="valueIndex" @change="onValueChange">
            <option v-for="column in columns" :key="`v-${column.index}`" :value="column.index">
              {{ column.name }}（{{ kindLabel(column.kind) }}）
            </option>
          </select>
        </label>
      </div>
      <label class="series-name">
        数据序列名称
        <input v-model="seriesName" type="text" placeholder="实测值（默认）" />
      </label>
      <label class="check reverse-check">
        <input v-model="reverse" type="checkbox" />
        倒序排列（导入后反转行顺序）
      </label>
      <p class="hint" :class="{ error: blocking }">{{ summary }}</p>
    </template>
  </section>
</template>

<script setup>
import { computed, ref } from "vue";
import { analyzeColumns, buildSeriesPayload, countValid, kindLabel, parseCsv, pickDefaultColumns } from "../csv";

const MIN_SAMPLES = 20;

const emit = defineEmits(["change"]);

const fileName = ref("");
const header = ref([]);
const body = ref([]);
const columns = ref([]);
const timeIndex = ref(0);
const valueIndex = ref(0);
const seriesName = ref("实测值");
const reverse = ref(false);
const valid = ref(0);
const missing = ref(0);
const error = ref("");

const blocking = computed(() => {
  if (!header.value.length) return false;
  if (body.value.length < MIN_SAMPLES) return true;
  return timeIndex.value === valueIndex.value || valid.value === 0;
});

const ready = computed(() => Boolean(header.value.length) && !blocking.value);

const summary = computed(() => {
  if (!header.value.length) return "";
  if (body.value.length < MIN_SAMPLES) {
    return `共 ${body.value.length} 行，少于 ${MIN_SAMPLES} 行，无法建模`;
  }
  if (timeIndex.value === valueIndex.value) return "时间轴与数据不能是同一字段";
  const parts = [`共 ${body.value.length} 行`, `有效数值 ${valid.value} 个`];
  if (missing.value) parts.push(`缺失 ${missing.value} 个（导入后插值）`);
  if (valid.value === 0) parts.push("所选数据字段没有可解析的浮点值");
  return parts.join(" · ");
});

function emitChange() {
  emit("change", {
    ready: ready.value,
    count: body.value.length,
    valid: valid.value,
    missing: missing.value,
    fileName: fileName.value,
    error: error.value,
  });
}

function recalc() {
  if (!body.value.length || timeIndex.value === valueIndex.value) {
    valid.value = 0;
    missing.value = 0;
  } else {
    const result = countValid(body.value, valueIndex.value);
    valid.value = result.valid;
    missing.value = result.missing;
  }
  emitChange();
}

function resetData() {
  header.value = [];
  body.value = [];
  columns.value = [];
  valid.value = 0;
  missing.value = 0;
}

function onTimeChange(event) {
  timeIndex.value = Number(event.target.value);
  recalc();
}

function onValueChange(event) {
  valueIndex.value = Number(event.target.value);
  recalc();
}

async function onFile(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  fileName.value = file.name;
  error.value = "";
  try {
    const rows = parseCsv(await file.text());
    if (!rows.length) throw new Error("CSV 文件为空");
    if (rows.length < 2) throw new Error("CSV 至少需要表头 + 1 行数据");
    const info = analyzeColumns(rows);
    if (info.header.length < 2) throw new Error("CSV 至少需要 2 个字段（时间轴 + 数据）");
    header.value = info.header;
    body.value = info.body;
    columns.value = info.columns;
    const picked = pickDefaultColumns(info.columns);
    timeIndex.value = picked.timeIndex;
    valueIndex.value = picked.valueIndex;
    recalc();
  } catch (err) {
    resetData();
    error.value = err?.message || "读取 CSV 失败";
    emitChange();
  }
}

function payload() {
  if (!ready.value) return null;
  const rows = reverse.value ? [...body.value].reverse() : body.value;
  return buildSeriesPayload(rows, header.value, timeIndex.value, valueIndex.value, seriesName.value);
}

function reset() {
  fileName.value = "";
  error.value = "";
  seriesName.value = "实测值";
  reverse.value = false;
  resetData();
  emitChange();
}

defineExpose({ payload, reset });
</script>

<style scoped>
.inline {
  margin: 0;
}

.column-select {
  margin-top: 12px;
}

.series-name {
  margin-top: 12px;
}

.reverse-check {
  margin-top: 10px;
}

.hint.error {
  color: var(--danger);
}

input[type="file"] {
  padding: 6px;
  background: #fbfcfd;
}
</style>
