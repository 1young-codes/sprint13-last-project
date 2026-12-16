export async function requestLogo(url, options = {}) {
  const timeout = AbortSignal.timeout(30000)
  const signal = options.signal ? AbortSignal.any([timeout, options.signal]) : timeout
  let response
  try {
    response = await fetch(url, { ...options, signal })
  } catch {
    throw new Error('로고 서버에 연결하지 못했습니다. 연결 상태를 확인해 주세요.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) {
    const error = new Error(typeof body?.detail === 'string' ? body.detail : '로고 요청을 처리하지 못했습니다.')
    error.status = response.status
    throw error
  }
  return body
}

// 같은 입력으로 결과에 다시 들어가면 새 작업을 만들지 않고 기존 번호를 조회한다.
const pending = new Map()

export async function startLogo(api, store, regenerate = false) {
  const fields = {
    store_name: store.name, category: store.category, mood: store.mood, note: store.bio,
    logo_type: store.logoOptions?.logo_type || 'symbol_only',
    colors: store.logoOptions?.colors, avoid: store.logoOptions?.avoid,
  }
  const form = new FormData()
  for (const [key, value] of Object.entries(fields)) form.set(key, value?.trim() || '')
  if (!form.get('category')) throw new Error('입력 단계에서 업종을 입력해 주세요.')
  const key = 'store-sns.logo:' + api + ':' + form.get('store_name')
  const input = JSON.stringify(Object.fromEntries(form))
  const token = key + ':' + input
  if (pending.has(token)) return pending.get(token)
  if (!regenerate) {
    try {
      const saved = JSON.parse(localStorage.getItem(key))
      if (saved?.input === input && saved.id) return saved.id
    } catch {
      // 이전 형식의 작업 번호만으로는 입력 조건을 비교할 수 없다.
    }
  }

  const request = requestLogo(api + '/logos', { method: 'POST', body: form }).then(result => {
    if (!result.logo_id) throw new Error('로고 작업 번호를 받지 못했습니다.')
    try {
      localStorage.setItem(key, JSON.stringify({ input, id: result.logo_id }))
    } catch {
      // 저장이 막힌 브라우저에서도 현재 화면에서 작업을 조회할 수 있다.
    }
    return result.logo_id
  })
  pending.set(token, request)
  try {
    return await request
  } finally {
    pending.delete(token)
  }
}

export function logoPaths(job) {
  const prefix = '/logos/' + encodeURIComponent(job.logo_id) + '/candidates/'
  const paths = job.candidates?.map(item => item.image_url)
  if (!paths?.length || paths.some((path, i) => path !== prefix + i + '.png')) {
    throw new Error('로고 후보를 불러오지 못했습니다.')
  }
  return paths
}
