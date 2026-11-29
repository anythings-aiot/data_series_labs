<template>
  <aside class="panel">
    <template v-if="mode === 'generator'">
    <section class="card">
      <h2>采样与时长</h2>
      <div class="field-grid">
        <label>
          采样率 (Hz)
          <input type="number" min="0.01" max="1000" step="1" v-model.number="form.generator.sample_rate" />
        </label>
        <label>
          时长 (秒)
          <input type="number" min="1" step="10" v-model.number="form.generator.duration" />
        </label>
        <label>
          起始时间 (秒)
          <input type="number" step="1" v-model.number="form.generator.start_time" />
        </label>
        <label>
          随机种子
          <input type="number" step="1" v-model.number="form.generator.seed" />
        </label>
      </div>
      <p class="hint">采样间隔 {{ dtText }} 秒，样本数 {{ count }} 个</p>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>基准曲线</h2>
        <button class="ghost" type="button" @click="addComponent">添加组件</button>
      </div>
      <div v-if="!form.generator.components.length" class="hint">没有组件时基准曲线为 0</div>
      <div v-for="(comp, index) in form.generator.components" :key="index" class="component">
        <div class="component-head">
          <select v-model="comp.type" @change="applyDefaults(comp)">
            <option v-for="(spec, key) in specs.baseline" :key="key" :value="key">{{ spec.label }}</option>
          </select>
          <label class="weight">
            权重
            <input type="number" step="0.1" v-model.number="comp.weight" />
          </label>
          <button class="ghost danger" type="button" @click="removeComponent(index)">删除</button>
        </div>
        <div class="field-grid">
          <label v-for="param in paramSpecs(comp.type)" :key="param.key">
            {{ param.label }}
            <input
              v-if="param.type === 'points'"
              type="text"
              :value="pointsText(comp.params[param.key])"
              @change="setPoints(comp, param.key, $event)"
            />
            <input v-else type="number" :step="param.step || 1" v-model.number="comp.params[param.key]" />
          </label>
        </div>
      </div>
    </section>

    <section class="card">
      <h2>噪声</h2>
      <div class="field-grid">
        <label>
          类型
          <select v-model="form.generator.noise.type">
            <option v-for="(spec, key) in specs.noise" :key="key" :value="key">{{ spec.label }}</option>
          </select>
        </label>
        <label v-for="param in noiseParams" :key="param.key">
          {{ param.label }}
          <input type="number" :step="param.step || 1" v-model.number="form.generator.noise.params[param.key]" />
        </label>
        <label>
          标准差下限
          <input type="number" min="0" step="0.1" v-model.number="form.generator.noise.variance_range[0]" />
        </label>
        <label>
          标准差上限
          <input type="number" min="0" step="0.1" v-model.number="form.generator.noise.variance_range[1]" />
        </label>
        <label>
          方差变化
          <select v-model="form.generator.noise.variance_mode">
            <option value="piecewise">分段随机</option>
            <option value="linear">线性过渡</option>
          </select>
        </label>
        <label>
          分段数
          <input type="number" min="1" max="50" step="1" v-model.number="form.generator.noise.segments" />
        </label>
      </div>
    </section>

    <section class="card">
      <h2>数据扰动</h2>
      <div class="field-grid">
        <label>
          缺失比例
          <input type="number" min="0" max="1" step="0.01" v-model.number="form.generator.disturbance.missing_rate" />
        </label>
        <label>
          异常点比例
          <input type="number" min="0" max="1" step="0.01" v-model.number="form.generator.disturbance.outlier_rate" />
        </label>
        <label>
          异常幅度 (倍标准差)
          <input type="number" min="0" step="0.5" v-model.number="form.generator.disturbance.outlier_scale" />
        </label>
        <label>
          量化步长
          <input type="number" min="0" step="0.01" v-model.number="form.generator.disturbance.quantization" />
        </label>
      </div>
    </section>
    </template>

    <section class="card">
      <h2>预测设置</h2>
      <div class="field-grid">
        <label>
          测试集比例
          <input type="number" min="0.05" max="0.5" step="0.05" v-model.number="form.forecast.test_ratio" />
        </label>
        <label>
          预测步数（留空按比例）
          <input type="number" min="5" step="10" :value="form.forecast.horizon ?? ''" @input="setHorizon" />
        </label>
        <label>
          纯预测步数（测试集之外）
          <input type="number" min="0" max="2000" step="10" v-model.number="form.forecast.extra_horizon" />
        </label>
      </div>
      <label class="check">
        <input type="checkbox" v-model="form.forecast.seasonal" />
        自动季节项（检测周期，同时用于 ARIMA 与 LSTM）
      </label>

      <div class="subhead">ARIMA</div>
      <label class="check">
        <input type="checkbox" v-model="form.forecast.arima.auto" />
        自动定阶（按 AIC 搜索）
      </label>
      <div class="field-grid" v-if="form.forecast.arima.auto">
        <label>p 上限<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.p_max" /></label>
        <label>d 上限<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.d_max" /></label>
        <label>q 上限<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.q_max" /></label>
      </div>
      <div class="field-grid" v-else>
        <label>p<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.p" /></label>
        <label>d<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.d" /></label>
        <label>q<input type="number" min="0" max="5" step="1" v-model.number="form.forecast.arima.q" /></label>
      </div>

      <div class="subhead">LSTM</div>
      <div class="field-grid">
        <label>滑动窗口<input type="number" min="2" max="200" step="1" v-model.number="form.forecast.lstm.lookback" /></label>
        <label>隐层维度<input type="number" min="4" max="512" step="8" v-model.number="form.forecast.lstm.hidden_size" /></label>
        <label>层数<input type="number" min="1" max="4" step="1" v-model.number="form.forecast.lstm.num_layers" /></label>
        <label>dropout<input type="number" min="0" max="0.9" step="0.05" v-model.number="form.forecast.lstm.dropout" /></label>
        <label>训练轮数<input type="number" min="1" max="1000" step="10" v-model.number="form.forecast.lstm.epochs" /></label>
        <label>批大小<input type="number" min="1" max="512" step="8" v-model.number="form.forecast.lstm.batch_size" /></label>
        <label>学习率<input type="number" min="0.0001" max="1" step="0.001" v-model.number="form.forecast.lstm.lr" /></label>
        <label>提前停止轮数<input type="number" min="1" max="100" step="1" v-model.number="form.forecast.lstm.patience" /></label>
        <label>训练集比例<input type="number" min="0.5" max="0.95" step="0.05" v-model.number="form.forecast.lstm.train_ratio" /></label>
      </div>
    </section>
  </aside>
</template>

<script setup>
import { computed } from "vue";

const props = defineProps({
  form: { type: Object, required: true },
  specs: { type: Object, required: true },
  mode: { type: String, default: "generator" },
});

const dtText = computed(() => {
  const rate = Number(props.form.generator.sample_rate);
  if (!rate || rate <= 0) return "-";
  return (1 / rate).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
});

const count = computed(() => {
  const rate = Number(props.form.generator.sample_rate);
  const duration = Number(props.form.generator.duration);
  if (!rate || rate <= 0 || !duration || duration <= 0) return 0;
  return Math.floor(duration * rate) + 1;
});

const noiseParams = computed(() => props.specs.noise[props.form.generator.noise.type]?.params || []);

function paramSpecs(type) {
  return props.specs.baseline[type]?.params || [];
}

function defaultsFor(type) {
  const params = {};
  for (const spec of paramSpecs(type)) {
    params[spec.key] = Array.isArray(spec.default) ? spec.default.map((item) => [...item]) : spec.default;
  }
  return params;
}

function applyDefaults(comp) {
  comp.params = defaultsFor(comp.type);
}

function addComponent() {
  props.form.generator.components.push({ type: "constant", weight: 1, params: defaultsFor("constant") });
}

function removeComponent(index) {
  props.form.generator.components.splice(index, 1);
}

function pointsText(points) {
  if (!Array.isArray(points)) return "";
  return points.map((point) => `${point[0]}:${point[1]}`).join(", ");
}

function setPoints(comp, key, event) {
  const parsed = event.target.value
    .split(",")
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => {
      const [t, y] = chunk.split(":").map((part) => Number(part.trim()));
      return [t, y];
    })
    .filter((point) => Number.isFinite(point[0]) && Number.isFinite(point[1]));
  comp.params[key] = parsed;
  event.target.value = pointsText(parsed);
}

function setHorizon(event) {
  const raw = event.target.value;
  props.form.forecast.horizon = raw === "" ? null : Number(raw);
}
</script>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.component {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  margin-bottom: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.component-head {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 110px auto;
  gap: 8px;
  align-items: end;
}

.weight {
  min-width: 0;
}
</style>
