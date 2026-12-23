<script setup>
import { computed, onUnmounted, ref, watch } from 'vue'
import TensorMap from './TensorMap.vue'
import { imageUrl, number } from './format.js'

const props = defineProps({
  result: { type: Object, required: true },
  mode: String,
  busy: Boolean,
  canAugment: Boolean,
})
const augment = defineModel('augment', { type: Boolean })
const margin = defineModel('margin', { default: null })
const emit = defineEmits(['mode', 'calculate'])
const index = ref(0)
const channel = ref(0)
const rate = ref(0.01)
const playing = ref(false)
let timer

const isBack = computed(() => props.mode === 'backward')
const training = computed(() => props.result.training)
// 前向展示真实推理节点，反向展示训练损失与梯度节点。
const steps = computed(() => {
  if (isBack.value) {
    return training.value?.steps ?? []
  }
  return props.result.forward
})
const active = computed(() => steps.value[index.value])
const maps = computed(() => active.value?.maps?.map(group => group[channel.value] ?? group[0]) ?? [])
const channels = computed(() => active.value?.maps?.[0]?.length ?? 0)
const signed = computed(() => Boolean(active.value?.gradient))
const bounds = computed(() => {
  const values = maps.value.flatMap(map => map.values.slice(0, map.count ?? map.values.length))
  return { low: Math.min(...values), high: Math.max(...values) }
})
const detail = computed(() => active.value?.detail)
const hasUpdate = computed(() => isBack.value && training.value && index.value === steps.value.length - 1)
const marginLimit = computed(() => {
  if (props.result.archive.task === 'task3') {
    return 4
  }
  return 2
})
const invalidMargin = computed(() => margin.value !== null && margin.value !== ''
  && !(margin.value > 0 && margin.value < marginLimit.value))

function move(to) {
  index.value = to
  channel.value = 0
}

function stop() {
  if (timer) {
    clearInterval(timer)
  }
  timer = undefined
  playing.value = false
}

function play() {
  if (playing.value) {
    stop()
    return
  }
  if (index.value === steps.value.length - 1) {
    move(0)
  }
  playing.value = true
  timer = setInterval(() => {
    if (index.value + 1 >= steps.value.length) {
      stop()
      return
    }
    move(index.value + 1)
  }, 1800)
}

watch([() => props.mode, () => props.result], () => {
  stop()
  move(0)
  if (training.value) {
    rate.value = training.value.learningRate
  }
}, { immediate: true })
onUnmounted(stop)

function mapLabel(position) {
  const custom = active.value.mapLabels?.[position]
  if (custom !== undefined && custom !== null) {
    return custom
  }
  if (!isBack.value && maps.value.length > 1) {
    const forward = props.result.forwardLabels[position]
    if (forward !== undefined && forward !== null) {
      return forward
    }
  }
  if (active.value.gradient) {
    return '当前张量第 1 行 · 梯度'
  }
  return '张量窗口'
}
</script>

<template>
  <section class="panel explorer" aria-labelledby="explorer-title">
    <div class="section-head">
      <div>
        <p class="eyebrow">逐步查看</p>
        <h2 id="explorer-title">模型如何计算</h2>
      </div>
      <div class="segmented" aria-label="传播方向">
        <button type="button" :aria-pressed="mode === 'forward'" @click="emit('mode', 'forward')">前向传播</button>
        <button type="button" :aria-pressed="mode === 'backward'" @click="emit('mode', 'backward')">反向传播</button>
      </div>
    </div>

    <div v-if="isBack" class="training-setup">
      <p>取一组来自训练划分的样本，用当前检查点计算一次损失和梯度。归一化层使用检查点的运行统计量。</p>
      <form class="training-controls" @submit.prevent="emit('calculate')">
        <label v-if="result.archive.margin" class="margin-field">演示间隔 m
          <input v-model.number="margin" type="number" step="any" :placeholder="String(result.archive.margin)"
            :aria-invalid="invalidMargin">
        </label>
        <label v-if="canAugment" class="check"><input v-model="augment" type="checkbox"> 预览训练增强</label>
        <button type="submit" class="secondary" :disabled="busy || invalidMargin">{{ busy ? '正在计算…' : '计算一次反向传播' }}</button>
      </form>
      <p v-if="invalidMargin" class="caption" role="alert">请输入大于 0 且小于 {{ marginLimit }} 的间隔，留空使用归档值。</p>
      <template v-if="training">
        <div class="training-samples">
          <figure v-for="(image, i) in training.samples" :key="i">
            <img :src="imageUrl(image.path)" :alt="training.roles[i] + ' ' + image.className">
            <figcaption><strong>{{ training.roles[i] }}</strong><span>{{ image.character }} · {{ image.drawer }} 号</span></figcaption>
          </figure>
          <div class="loss"><span>这组样本的损失</span><strong>{{ number(training.loss, 6) }}</strong></div>
        </div>
        <p v-if="training.mining" class="caption">
          半困难采样 · 比较同一书写编号的 {{ training.mining.candidateCount }} 个异类字符 ·
          {{ training.mining.matched ? '找到满足间隔条件的负例' : '保留随机负例' }}
        </p>
      </template>
      <p v-else class="status" role="status">{{ busy ? '正在计算训练样本的梯度…' : '点击上方按钮生成训练步骤。' }}</p>
    </div>

    <div v-if="active" class="explorer-grid">
      <div class="flow">
        <div class="flow-head"><strong>运算步骤</strong><span>{{ index + 1 }} / {{ steps.length }}</span></div>
        <ol>
          <li v-for="(step, i) in steps" :key="i">
            <button type="button" :aria-current="i === index ? 'step' : undefined" @click="stop(); move(i)">
              <span>{{ i + 1 }}</span>{{ step.title }}
            </button>
          </li>
        </ol>
      </div>
      <article class="inspector" aria-live="polite">
        <div class="inspector-top">
          <div>
            <h3>{{ active.title }}</h3>
            <p>{{ active.note }}</p>
          </div>
          <div class="step-controls">
            <button type="button" class="small" title="上一步" aria-label="上一步" :disabled="index === 0" @click="stop(); move(index - 1)">←</button>
            <button type="button" class="small play" :aria-label="playing ? '暂停播放' : '自动播放'" @click="play">{{ playing ? '暂停' : '播放' }}</button>
            <button type="button" class="small" title="下一步" aria-label="下一步" :disabled="index === steps.length - 1" @click="stop(); move(index + 1)">→</button>
          </div>
        </div>
        <div v-if="active.formula" class="formula">{{ active.formula }}</div>
        <dl v-if="active.values" class="data-values">
          <div v-for="(value, label) in active.values" :key="label"><dt>{{ label }}</dt><dd>{{ number(value, 6) }}</dd></div>
        </dl>
        <template v-if="maps.length">
          <div class="tensor-meta">
            <span class="shape">输出形状 <code>[{{ active.shape.join(', ') }}]</code></span>
            <label v-if="channels > 1" class="channel">
              {{ active.title.includes('注意力') ? '注意力头' : '显示通道' }} {{ channel + 1 }} / {{ channels }}
              <input v-model.number="channel" type="range" min="0" :max="channels - 1" step="1">
            </label>
          </div>
          <div class="tensor-grid">
            <TensorMap v-for="(map, position) in maps" :key="position" :matrix="map"
              :label="mapLabel(position)" :signed="signed" :low="bounds.low" :high="bounds.high" />
          </div>
          <p class="caption">{{ signed ? '蓝色为负梯度，玫红为正梯度。' : '颜色越深，当前窗口中的数值越大。' }}
            窗口最多显示 24 × 24 格；空间特征图按原格点等距离采样，序列与向量显示开头部分。
          </p>
        </template>
        <details v-if="detail" class="convolution">
          <summary>展开一次卷积的逐项计算</summary>
          <p class="caption">查询图 · 输出通道 {{ detail.channel }} · 位置 [{{ detail.row }}, {{ detail.col }}]（从 0 开始）</p>
          <div class="conv-grid">
            <TensorMap :matrix="detail.patch" label="输入窗口" />
            <TensorMap :matrix="detail.kernel" label="卷积核" signed />
            <TensorMap :matrix="detail.products" label="逐项乘积" signed />
          </div>
          <div class="formula">{{ number(detail.dot, 7) }} + ({{ number(detail.bias, 7) }}) = {{ number(detail.sum, 7) }}<br>
            模型输出 {{ number(detail.actual, 7) }}</div>
        </details>
        <div v-if="hasUpdate" class="update">
          <label class="rate-field">SGD 演示学习率 η
            <input v-model.number="rate" type="number" min="0" max="1" step="any">
          </label>
          <p class="caption">表中列出代表层的梯度均方根，以及该层绝对梯度最大的一个权重。位置为展平后的索引。</p>
          <div class="table-scroll">
            <table>
              <thead><tr><th>参数层</th><th>位置</th><th>梯度 RMS</th><th>当前权重</th><th>该位置梯度</th><th>更新后预览</th></tr></thead>
              <tbody><tr v-for="item in training.gradients" :key="item.name">
                <td><code>{{ item.name }}</code></td><td>{{ item.index }}</td><td>{{ number(item.rms, 7) }}</td>
                <td>{{ number(item.weight, 7) }}</td><td>{{ number(item.gradient, 7) }}</td>
                <td>{{ typeof rate === 'number' && rate >= 0 && rate <= 1 ? number(item.weight - rate * item.gradient, 7) : '—' }}</td>
              </tr></tbody>
            </table>
          </div>
          <p class="caption">这里的数值仅用于演示，磁盘权重和后续预测均保持原样。</p>
        </div>
      </article>
    </div>
  </section>
</template>
