import { readBios, sampleStoreBios } from '../storeProfile.js'
import { USE_SAMPLE } from './postApi.js'

// 가게 소개글 후보 (문서의 GET /store/bio-suggestions).
// 서버 주소는 postApi.js와 같이 frontend/.env.local의 VITE_API_URL을 쓴다. 비어 있으면 예시 후보를 돌려준다.

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const BIO_TIMEOUT_MS = 30000 // 활용 예시 추천(25초)과 같은 문구 모델이라 조금 넉넉하게 잡았다. 실제 서버에서는 아직 재지 못했다
const SAMPLE_BIO_MS = 800

// 가게 정보로 소개글 후보(최대 3개, 각 150자 이하)를 받는다. 실패하거나 늦으면 빈 목록. 예외를 내지 않는다.
//   store: { name, category, mood, bio }. bio는 사장님이 직접 쓴 소개로, 서버에는 note로 보낸다
//   signal: 화면을 떠나서 답이 필요 없어지면 취소할 때 쓴다
export async function getStoreBios(store, { signal } = {}) {
  const name = (store.name ?? '').trim()
  if (!name) return []
  if (USE_SAMPLE) return sampleBios(store, signal)

  const query = new URLSearchParams({ store_name: name })
  for (const [key, value] of [['category', store.category], ['mood', store.mood], ['note', store.bio]]) {
    if ((value ?? '').trim()) query.set(key, value.trim())
  }
  const timeout = AbortSignal.timeout(BIO_TIMEOUT_MS)
  const both = signal ? AbortSignal.any([signal, timeout]) : timeout
  try {
    const response = await fetch(`${API_URL}/store/bio-suggestions?${query}`, { signal: both })
    if (!response.ok) return []
    return readBios(await response.json())
  } catch {
    return []
  }
}

function sampleBios(store, signal) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(sampleStoreBios(store)), SAMPLE_BIO_MS)
    signal?.addEventListener('abort', () => {
      clearTimeout(timer)
      resolve([])
    })
  })
}
