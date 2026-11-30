export function imageUrl(path) {
  return '/api/image?path=' + encodeURIComponent(path)
}

export function number(value, digits = 5) {
  if (typeof value !== 'number') return value ?? '—'
  if (value && Math.abs(value) < 10 ** -digits) return value.toExponential(2)
  return Number(value.toFixed(digits)).toString()
}

export function percent(value) {
  return typeof value === 'number' ? (value * 100).toFixed(2) + '%' : '—'
}

export async function api(path, options) {
  const response = await fetch(path, options)
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) throw new Error(data?.error ?? '无法连接本地 Python 后端，请检查服务是否启动。')
  return data
}
