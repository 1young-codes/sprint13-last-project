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

export async function createLogo(api, store, form) {
  const fields = { store_name: store.name, category: store.category, mood: store.mood, note: store.bio }
  for (const [key, value] of Object.entries(fields)) form.set(key, value?.trim() || '')
  if (!form.get('category')) throw new Error('입력 단계에서 업종을 저장해 주세요.')
  const result = await requestLogo(api + '/logos', { method: 'POST', body: form })
  if (!result.logo_id) throw new Error('로고 작업 번호를 받지 못했습니다.')
  return result.logo_id
}

export function logoPaths(job) {
  const prefix = '/logos/' + encodeURIComponent(job.logo_id) + '/candidates/'
  const paths = job.candidates?.map(item => item.image_url)
  if (!paths?.length || paths.some((path, i) => path !== prefix + i + '.png')) {
    throw new Error('로고 후보를 불러오지 못했습니다.')
  }
  return paths
}
