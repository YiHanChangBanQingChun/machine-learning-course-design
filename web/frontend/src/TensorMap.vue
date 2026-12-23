<script setup>
import { computed, nextTick, ref, watchEffect } from 'vue'
import { number } from './format.js'

const props = defineProps({
  matrix: { type: Object, required: true },
  low: { type: Number, default: null },
  high: { type: Number, default: null },
  signed: Boolean,
  label: String,
})
const canvas = ref(null)
const cursor = ref(null)
// 色标范围可由外部统一指定，否则由当前矩阵数值决定。
const range = computed(() => {
  const low = props.low === null ? Math.min(...props.matrix.values) : props.low
  const high = props.high === null ? Math.max(...props.matrix.values) : props.high
  return { low: low, high: high }
})
const rows = computed(() => Array.from({ length: Math.min(props.matrix.rows, 8) }, (_, row) =>
  props.matrix.values.slice(row * props.matrix.cols, row * props.matrix.cols + Math.min(props.matrix.cols, 8))))

function mix(from, to, magnitude) {
  const channels = from.map((value, index) => Math.round(value + (to[index] - value) * magnitude))
  const color = 'rgb(' + channels.join(',') + ')'
  return color
}

watchEffect(() => {
  const { rows, cols, count, values } = props.matrix
  const { low, high } = range.value
  const signed = props.signed
  const limit = count === undefined || count === null ? values.length : count
  cursor.value = null
  nextTick(() => {
    if (!canvas.value) {
      return
    }
    const context = canvas.value.getContext('2d')
    for (let index = 0; index < values.length; index++) {
      const value = values[index]
      if (index >= limit) {
        context.fillStyle = '#e7e9ef'
      } else if (signed) {
        const bound = Math.max(Math.abs(low), Math.abs(high)) || 1
        let target = [55, 98, 173]
        if (value >= 0) {
          target = [172, 61, 114]
        }
        context.fillStyle = mix([247, 245, 247], target, Math.abs(value) / bound)
      } else {
        const span = high - low || 1
        context.fillStyle = mix([244, 243, 253], [73, 52, 147], (value - low) / span)
      }
      context.fillRect(index % cols, Math.floor(index / cols), 1, 1)
    }
  })
})

function locate(event) {
  const box = canvas.value.getBoundingClientRect()
  const col = Math.min(props.matrix.cols - 1, Math.floor((event.clientX - box.left) * props.matrix.cols / box.width))
  const row = Math.min(props.matrix.rows - 1, Math.floor((event.clientY - box.top) * props.matrix.rows / box.height))
  const index = row * props.matrix.cols + col
  const limit = props.matrix.count === undefined || props.matrix.count === null
    ? props.matrix.values.length : props.matrix.count
  if (row >= 0 && col >= 0 && index < limit) {
    const sourceRow = props.matrix.rowIndices?.[row]
    const sourceCol = props.matrix.colIndices?.[col]
    cursor.value = {
      row: sourceRow === undefined || sourceRow === null ? row : sourceRow,
      col: sourceCol === undefined || sourceCol === null ? col : sourceCol,
      value: props.matrix.values[index],
    }
  } else {
    cursor.value = null
  }
}
</script>

<template>
  <figure class="tensor-map">
    <figcaption v-if="label">{{ label }}</figcaption>
    <canvas ref="canvas" :width="matrix.cols" :height="matrix.rows" role="img"
      :aria-label="(label ?? '张量窗口') + '，' + matrix.rows + ' 行 ' + matrix.cols + ' 列'"
      @pointermove="locate" @pointerleave="cursor = null"></canvas>
    <p class="caption map-range">
      {{ cursor ? '[' + cursor.row + ', ' + cursor.col + '] = ' + number(cursor.value) : number(range.low) + ' 至 ' + number(range.high) }}
    </p>
    <details class="numeric">
      <summary>查看数字窗口<template v-if="matrix.rows > 8 || matrix.cols > 8">（左上 8 × 8）</template></summary>
      <div class="table-scroll">
        <table :aria-label="(label ?? '张量') + '的数值窗口'">
          <tbody><tr v-for="(row, y) in rows" :key="y"><td v-for="(value, x) in row" :key="x">
            {{ y * matrix.cols + x < (matrix.count ?? matrix.values.length) ? number(value, 3) : '—' }}
          </td></tr></tbody>
        </table>
      </div>
    </details>
  </figure>
</template>
