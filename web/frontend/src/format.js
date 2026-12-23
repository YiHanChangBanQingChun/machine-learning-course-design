// 数值格式化与本地后端请求工具。

export function imageUrl(path) {
  // 样本路径为相对路径，查询参数需转义特殊字符。
  const url = '/api/image?path=' + encodeURIComponent(path)
  return url
}

export function number(value, digits = 5) {
  if (typeof value !== 'number') {
    if (value === null || value === undefined) {
      return '—'
    }
    return value
  }
  // 极小的非零数值改用科学计数法，避免四舍五入后显示为零。
  if (value && Math.abs(value) < 10 ** -digits) {
    return value.toExponential(2)
  }
  const rounded = Number(value.toFixed(digits))
  const text = rounded.toString()
  return text
}

export function percent(value) {
  if (typeof value === 'number') {
    const scaled = (value * 100).toFixed(2)
    return scaled + '%'
  }
  return '—'
}

export async function api(path, options) {
  const response = await fetch(path, options)
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) {
    let message = '无法连接本地 Python 后端，请检查服务是否启动。'
    if (data && data.error) {
      message = data.error
    }
    throw new Error(message)
  }
  return data
}
