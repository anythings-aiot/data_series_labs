<template>
  <div ref="container" class="chart" :style="{ height }"></div>
</template>

<script setup>
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import * as echarts from "echarts";

const props = defineProps({
  option: { type: Object, required: true },
  height: { type: String, default: "320px" },
});

const container = ref(null);
let chart = null;

function render() {
  if (!chart || !props.option) return;
  chart.setOption(props.option, true);
}

function resize() {
  if (chart) chart.resize();
}

onMounted(() => {
  chart = echarts.init(container.value);
  render();
  window.addEventListener("resize", resize);
});

watch(() => props.option, render, { deep: true });

onBeforeUnmount(() => {
  window.removeEventListener("resize", resize);
  if (chart) chart.dispose();
  chart = null;
});

function download(name) {
  if (!chart) return;
  const url = chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: "#ffffff" });
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
}

defineExpose({ download });
</script>
