<script setup>
import { computed, onMounted, ref, shallowRef, watch } from 'vue'
import { api, number, percent } from './format.js'

const names = {
  all: '全部图件',
  overview: '整体对照',
  task1: '任务 1',
  task2: '任务 2',
  task3: '任务 3',
  task4: '任务 4',
  'task-t': 'Transformer',
  paired: '逐题与错例',
}
const report = shallowRef(null)
const error = ref('')
const group = ref('all')
const chartId = ref('')
const search = ref('')
const showAll = ref(false)
// 按图组筛选已发布的图件。
const charts = computed(() => {
  const available = report.value && report.value.charts ? report.value.charts : []
  return available.filter(chart => group.value === 'all' || chart.group === group.value)
})
const active = computed(() => {
  const chosen = charts.value.find(chart => chart.id === chartId.value)
  return chosen || charts.value[0]
})
const mainRuns = computed(() => {
  if (report.value && report.value.summary && report.value.summary.overview) {
    return report.value.summary.overview.main_runs || []
  }
  return []
})
const inventory = computed(() => {
  const query = search.value.trim().toLowerCase()
  const rows = report.value && report.value.inventory ? report.value.inventory : []
  return rows.filter(row => [row.archive, row.task, row.architecture, row.protocol]
    .some(value => value && value.toLowerCase().includes(query)))
})
const shown = computed(() => {
  if (showAll.value) {
    return inventory.value
  }
  return inventory.value.slice(0, 10)
})
const rate = value => {
  if (value === '' || value === null || value === undefined) {
    return '—'
  }
  return percent(Number(value))
}
const runNames = { 'Task 1': '任务 1', 'Task 2': '任务 2', 'Task 3': '任务 3' }

async function load() {
  error.value = ''
  try {
    report.value = await api('/api/analysis')
  } catch (failure) {
    error.value = failure.message
  }
}

watch(search, () => { showAll.value = false })
onMounted(load)
</script>

<template>
  <section class="panel" aria-labelledby="report-title">
    <div class="section-head">
      <div><p class="eyebrow">任务 5</p><h2 id="report-title">实验结果分析</h2>
        <p>按任务查阅课程报告图表，并对照归档成绩和训练成本。</p></div>
      <a class="secondary" href="/api/analysis/source" target="_blank" rel="noopener">原始分析 ↗</a>
    </div>
    <p v-if="error" class="notice" role="alert">{{ error }} <button class="secondary" type="button" @click="load">重试</button></p>
    <p v-else-if="!report" class="status" role="status">正在读取实验图件…</p>
    <template v-else>
      <div class="filter-row" aria-label="图件分类">
        <button v-for="(name, id) in names" :key="id" type="button" class="secondary"
          :aria-pressed="id === group" @click="group = id">{{ name }}</button>
      </div>
      <div v-if="active" class="report-grid">
        <div class="chart-select" aria-label="报告图件">
          <button v-for="chart in charts" :key="chart.id" type="button"
            :aria-pressed="chart.id === active.id" @click="chartId = chart.id">{{ chart.label }}</button>
        </div>
        <figure class="report-figure">
          <figcaption><strong>{{ active.label }}</strong><a :href="'/api/charts/' + active.id" target="_blank" rel="noopener">查看原图 ↗</a></figcaption>
          <img :key="active.id" :src="'/api/charts/' + active.id" :alt="active.label">
        </figure>
      </div>
      <p v-else class="notice">这个分组没有可用图件。</p>
    </template>
  </section>

  <section v-if="mainRuns.length" class="panel" aria-labelledby="overview-title">
    <div class="section-head"><div><h2 id="overview-title">代表实验</h2><p>Lake 20-way 与 1,623 类闭集使用不同测试划分，分别解读成绩。</p></div></div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>任务</th><th>最佳验证</th><th>正式测试</th><th>正确 / 总数</th><th>轮时中位数</th></tr></thead>
        <tbody><tr v-for="row in mainRuns" :key="row.archive">
          <td>{{ runNames[row.label] ?? row.label }}</td><td>{{ rate(row.validation_accuracy) }}</td>
          <td>{{ rate(row.test_accuracy) }}</td><td>{{ row.test_correct }} / {{ row.test_count }}</td>
          <td>{{ number(row.median_epoch_seconds, 2) }} 秒</td>
        </tr></tbody>
      </table>
    </div>
  </section>

  <section v-if="report?.inventory.length" class="panel" aria-labelledby="inventory-title">
    <div class="section-head">
      <div><h2 id="inventory-title">运行归档</h2><p>{{ inventory.length }} / {{ report.inventory.length }} 项</p></div>
      <label class="search-field">筛选归档 <input v-model="search" type="search" placeholder="任务、架构或运行名称"></label>
    </div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>任务</th><th>归档</th><th>架构</th><th>验证</th><th>测试</th></tr></thead>
        <tbody><tr v-for="row in shown" :key="row.archive">
          <td>{{ row.task }}</td><td>{{ row.archive }}</td><td>{{ row.architecture || '—' }}</td>
          <td>{{ rate(row.validation_accuracy) }}</td><td>{{ rate(row.test_accuracy) }}</td>
        </tr></tbody>
      </table>
    </div>
    <button v-if="inventory.length > 10" class="text-button" type="button" @click="showAll = !showAll">
      {{ showAll ? '收起归档' : '查看全部 ' + inventory.length + ' 项' }}
    </button>
  </section>
</template>
