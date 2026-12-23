<script setup>
import { computed, onMounted, ref, shallowRef } from 'vue'
import SampleStage from './SampleStage.vue'
import Explorer from './Explorer.vue'
import AnalysisView from './AnalysisView.vue'
import { api, imageUrl, percent } from './format.js'

const labels = {
  task1: '任务 1',
  task2: '任务 2',
  task3: '任务 3',
  'task4-one': '任务 4 · 方式 1',
  'task4-closed': '任务 4 · 方式 2',
  'task-t': '扩展 · ViT',
  experiment: '扩展 · 1-shot',
  task5: '任务 5',
}
const catalog = shallowRef(null)
const initialTask = new URLSearchParams(location.search).get('task')
const taskId = ref(Object.hasOwn(labels, initialTask) ? initialTask : 'task1')
const title = computed(() => catalog.value?.tasks.find(task => task.id === taskId.value))
const archive = ref('')
const model = computed(() => title.value?.runs.find(run => run.id === archive.value))
const oneShot = computed(() => !['task4-closed', 'task-t'].includes(taskId.value))
const alphabets = computed(() => {
  const protocol = oneShot.value ? 'one-shot' : 'closed-set'
  return catalog.value?.alphabets[protocol] || []
})
const seed = ref(42)
const alphabet = ref('')
const result = shallowRef(null)
const busy = ref(false)
const connecting = ref(false)
const error = ref('')
const mode = ref('forward')
const augment = ref(false)
const margin = ref(null)
let request

const canRun = computed(() => {
  const hasModel = Boolean(model.value)
  const hasAlphabets = alphabets.value.length > 0
  const validSeed = Number.isInteger(seed.value) && seed.value >= 0 && seed.value <= 2147483647
  return hasModel && hasAlphabets && validSeed
})
const canAugment = computed(() => model.value?.translation || model.value?.affine || taskId.value === 'experiment')

function resetResult() {
  request?.abort()
  request = undefined
  busy.value = false
  error.value = ''
  result.value = null
}

function selectTask(id) {
  if (taskId.value !== id) {
    taskId.value = id
    const url = new URL(location.href)
    url.searchParams.set('task', id)
    history.replaceState(null, '', url)
  }
  resetResult()
  archive.value = title.value?.runs[0]?.id ?? ''
  alphabet.value = ''
  mode.value = 'forward'
  augment.value = false
  margin.value = null
  if (canRun.value) {
    calculate(false)
  }
}

function chooseArchive() {
  resetResult()
  augment.value = false
  margin.value = null
  if (canRun.value) {
    calculate(mode.value === 'backward')
  }
}

async function connect() {
  connecting.value = true
  error.value = ''
  try {
    catalog.value = await api('/api/catalog')
    selectTask(taskId.value)
  } catch (failure) {
    error.value = failure.message
  } finally {
    connecting.value = false
  }
}

async function calculate(backward = mode.value === 'backward') {
  if (!canRun.value) {
    return
  }
  request?.abort()
  const current = new AbortController()
  request = current
  busy.value = true
  error.value = ''
  const payload = {
    archive: archive.value,
    seed: seed.value,
    alphabet: alphabet.value || null,
    backward: backward,
    margin: null,
    augment: backward && Boolean(canAugment.value) && augment.value,
  }
  if (backward && typeof margin.value === 'number') {
    payload.margin = margin.value
  }
  try {
    const data = await api('/api/calculate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: current.signal,
    })
    if (request === current) {
      result.value = data
    }
  } catch (failure) {
    if (request === current && failure.name !== 'AbortError') {
      error.value = failure.message
    }
  } finally {
    if (request === current) {
      busy.value = false
    }
  }
}

function randomize() {
  seed.value = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1
  calculate()
}

function setMode(value) {
  mode.value = value
  if (value === 'backward' && !result.value?.training && canRun.value) {
    calculate(true)
  }
}

onMounted(connect)
</script>

<template>
  <header class="site-header">
    <a class="brand" href="./" aria-label="Omniglot 学习实验室首页">
      <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
      <span>Omniglot <strong>学习实验室</strong></span>
    </a>
    <span class="connection" :class="{ offline: !catalog }"><i></i>{{ catalog ? '本地实验数据' : connecting ? '正在连接' : '后端未连接' }}</span>
  </header>

  <div class="layout">
    <aside class="sidebar">
      <div class="nav-heading">课程实验</div>
      <nav aria-label="课程任务">
        <button v-for="item in catalog?.tasks" :key="item.id" type="button" class="nav-item"
          :class="{ active: item.id === taskId }" :aria-current="item.id === taskId ? 'page' : undefined"
          @click="selectTask(item.id)">
          <span>{{ labels[item.id] }}</span>
          <strong>{{ item.title }}</strong>
        </button>
      </nav>
      <div class="sidebar-foot" v-if="catalog">手写字符识别<br>与小样本学习</div>
    </aside>

    <main id="main-content">
      <section class="hero">
        <div class="hero-copy">
          <div class="hero-kicker">机器学习课程设计</div>
          <h1>看见字符，读懂模型</h1>
          <p>抽取一张真实手写图，追踪模型逐层如何计算，再用训练样本观察损失、梯度和权重更新。</p>
        </div>
        <div v-if="catalog?.glyphs.length" class="hero-glyphs" aria-hidden="true">
          <span v-for="path in catalog.glyphs" :key="path"><img :src="imageUrl(path)" alt=""></span>
        </div>
      </section>

      <div v-if="!catalog && error" class="panel notice" role="alert">
        {{ error }} <button class="secondary" type="button" @click="connect">重新连接</button>
      </div>

      <AnalysisView v-if="title && taskId === 'task5'" />

      <template v-else-if="title">
        <section class="panel task-panel" aria-labelledby="task-title">
          <div class="section-head">
            <div>
              <p class="eyebrow">{{ labels[taskId] }} · {{ title.protocol }}</p>
              <h2 id="task-title">{{ title.title }}</h2>
              <p>{{ title.description }}</p>
            </div>
            <div v-if="model" class="archive-stat" title="归档中记录的完整测试集准确率">
              <span>归档测试准确率</span><strong>{{ percent(model.accuracy) }}</strong>
            </div>
          </div>
          <div v-if="catalog.dataProblem" class="notice" role="alert">{{ catalog.dataProblem }}</div>
          <div v-if="!model" class="notice">未找到该任务的本地预训练检查点。将运行目录放入 runs 后重启后端。</div>
          <form v-else class="controls" @submit.prevent="calculate()">
            <label class="archive-field">预训练检查点
              <select v-model="archive" @change="chooseArchive">
                <option v-for="run in title.runs" :key="run.id" :value="run.id">
                  {{ run.preferred ? '报告代表 · ' : '' }}{{ run.label }}
                </option>
              </select>
            </label>
            <label>字母表
              <select v-model="alphabet">
                <option value="">随机字母表</option>
                <option v-for="name in alphabets" :key="name">{{ name }}</option>
              </select>
            </label>
            <label class="seed-field">抽样种子
              <input v-model.number="seed" type="number" min="0" max="2147483647" step="1" required>
            </label>
            <div class="form-actions">
              <button type="button" class="secondary" :disabled="!alphabets.length || busy" @click="randomize">↻ 随机换图</button>
              <button type="submit" class="primary" :disabled="!canRun || busy">运行预测</button>
            </div>
          </form>
          <div v-if="model" class="tags">
            <span>{{ model.architecture }}</span><span>{{ model.imageSize }} × {{ model.imageSize }} px</span>
            <span v-if="model.epoch">最佳轮次 {{ model.epoch }}</span>
            <span v-if="model.sampling">{{ ({ fixed: '固定三元组', epoch_random: '逐轮重采样', semi_hard: '半困难负例' })[model.sampling] ?? model.sampling }}</span>
            <span v-if="model.crossDrawer">跨书写编号负对</span>
          </div>
          <p v-if="busy" class="status" role="status">正在运行本地检查点并读取张量…</p>
          <p v-if="error" class="notice" role="alert">{{ error }}</p>
        </section>

        <template v-if="result">
          <SampleStage :key="result.archive.id + result.query.path + result.seed" :result="result" />
          <Explorer :key="taskId" :result="result" :mode="mode" :busy="busy" :can-augment="Boolean(canAugment)"
            v-model:augment="augment" v-model:margin="margin" @mode="setMode" @calculate="calculate(true)" />
          <details v-if="taskId !== 'experiment'" class="panel architecture">
            <summary>展开课程报告中的网络结构图</summary>
            <img :src="'/api/architecture/' + taskId" :alt="title.title + '课程报告结构图'" loading="lazy">
          </details>
        </template>
      </template>

      <footer>Omniglot · 手写字符识别与小样本学习</footer>
    </main>
  </div>
</template>
