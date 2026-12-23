<script setup>
import { computed, ref } from 'vue'
import { imageUrl, number, percent } from './format.js'

const props = defineProps({ result: { type: Object, required: true } })
const selected = ref(props.result.prediction.index)
const expanded = ref(false)
// 默认只显示前五个候选，展开后显示完整排名。
const predictions = computed(() => {
  if (expanded.value) {
    return props.result.rankings
  }
  return props.result.rankings.slice(0, 5)
})
const focused = computed(() => props.result.supports[selected.value])
const focusedRank = computed(() => props.result.rankings.find(row => row.index === selected.value))
// 闭集展示 Softmax 概率，20-way 展示距离或相似度原始数值。
const score = value => {
  if (props.result.scoreLabel === 'Softmax 概率') {
    return percent(value)
  }
  return number(value)
}

function strength(row) {
  const values = props.result.rankings.map(item => item.value)
  const low = Math.min(...values)
  const range = Math.max(...values) - low
  if (!range) {
    return 100
  }
  const position = (row.value - low) / range
  if (props.result.lowerIsBetter) {
    return 10 + 90 * (1 - position)
  }
  return 10 + 90 * position
}
</script>

<template>
  <section class="panel" aria-labelledby="sample-title">
    <div class="section-head">
      <div>
        <p class="eyebrow">样本与预测</p>
        <h2 id="sample-title">{{ result.supports.length ? '在候选图中找同类' : '在已知词表中识别字符' }}</h2>
      </div>
      <span class="outcome" :class="result.prediction.correct ? 'correct' : 'incorrect'">
        {{ result.prediction.correct ? '预测正确' : '预测有误' }}
      </span>
    </div>
    <div class="sample-grid">
      <div>
        <div class="sample-pair">
          <figure class="sample-figure">
            <img :src="imageUrl(result.query.path)" :alt="'查询图 ' + result.query.className">
            <figcaption><strong>查询图</strong><span>{{ result.query.character }} · 书写编号 {{ result.query.drawer }}</span></figcaption>
          </figure>
          <figure v-if="focused" class="sample-figure">
            <img :src="imageUrl(focused.path)" :alt="'候选图 ' + focused.className">
            <figcaption>
              <strong>{{ selected === result.prediction.index ? '模型首选' : '当前候选' }} · {{ selected + 1 }}</strong>
              <span>{{ focused.character }} · 排名 {{ focusedRank.rank }} · {{ score(focusedRank.value) }}</span>
            </figcaption>
          </figure>
          <div v-else class="class-result">
            <span>模型首选类</span><strong>{{ result.prediction.className }}</strong>
            <span>真实类别</span><strong>{{ result.targetName }}</strong>
          </div>
        </div>
        <p class="caption sample-caption">
          {{ result.query.alphabet.replaceAll('_', ' ') }} · seed {{ result.seed }}
          <template v-if="result.run"> · Lake {{ result.run }} · 真实同类为候选 {{ result.target + 1 }}</template>
          <template v-else> · 闭集留出测试图</template>
        </p>
        <div v-if="result.supports.length" class="gallery" aria-label="二十张候选字符">
          <button v-for="(image, index) in result.supports" :key="image.path" type="button"
            class="glyph-option" :class="{ chosen: index === selected, truth: index === result.target }"
            :aria-label="'候选 ' + (index + 1) + ' ' + image.character + (index === result.target ? '，真实同类' : '')"
            :aria-pressed="index === selected" @click="selected = index">
            <img :src="imageUrl(image.path)" alt=""><span>{{ index + 1 }}</span>
          </button>
        </div>
      </div>
      <div class="ranking">
        <div class="ranking-head"><strong>{{ result.scoreLabel }}</strong><span>{{ result.lowerIsBetter ? '越小越匹配' : '越大越匹配' }}</span></div>
        <ol>
          <li v-for="item in predictions" :key="item.index">
            <button v-if="result.supports.length" type="button" @click="selected = item.index"
              :aria-pressed="selected === item.index">
              <span>{{ item.rank }}</span>
              <span>候选 {{ item.index + 1 }}<small v-if="item.correct">同类</small></span>
              <strong>{{ score(item.value) }}</strong>
            </button>
            <div v-else class="rank-row">
              <span>{{ item.rank }}</span><span>{{ item.className }}<small v-if="item.correct">同类</small></span>
              <strong>{{ score(item.value) }}</strong>
            </div>
            <div class="rank-track" aria-hidden="true"><i :style="{ width: strength(item) + '%' }"></i></div>
          </li>
        </ol>
        <button v-if="result.rankings.length > 5" type="button" class="text-button" @click="expanded = !expanded">
          {{ expanded ? '收起排名' : '查看前 ' + result.rankings.length + ' 项' }}
        </button>
      </div>
    </div>
  </section>
</template>
