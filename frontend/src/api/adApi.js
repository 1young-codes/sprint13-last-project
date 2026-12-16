import { API_URL, USE_SAMPLE, absolute } from './postApi.js'
import * as sample from './sampleAdServer.js'

// 광고 만들기와 광고 고치기(후수정, #74) 서버와 주고받는 부분.
// 주소와 값은 docs/ad-post-edit-integration-contract.md(#80) 3-2장을 따른다. VITE_API_URL이 비면 sampleAdServer.js를 쓴다.
//
// 흐름:
// 1. 광고 만들기: POST /ads/guided (202, ad_id) → GET /ads/{ad_id}를 2초마다 → awaiting → /advance → ready | failed | cancelled. 중간에 그만두기 /cancel
// 2. 고치기: POST .../edit (해석) → 되물으면 .../answer → .../apply (202) → GET .../edit/{plan_id}를 2초마다 → done | failed
// 3. 버전: GET .../versions, POST .../revert (지우지 않고 current만 옮긴다)
//
// 이 파일의 함수는 예외를 내지 않는다. 돌려주는 값은 모두 같은 모양이다.
//   성공: { ok: true, body } (body는 서버 응답, 사진 주소는 서버 주소를 붙여 둠)
//   실패: { ok: false, status, message } (status: 서버 응답 코드. 연결이 끊기면 0과 offline: true)

const CONNECTION_ERROR = '서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.'
export const CONNECTION_MESSAGE = CONNECTION_ERROR

const adUrl = (adId = '', path = '') => `${API_URL}/ads${adId ? `/${encodeURIComponent(adId)}` : ''}${path}`

// 사진 주소(/ads/...)에 서버 주소를 붙인다. 문서가 정한 네 곳: 광고 하나, 수정 계획, 목록, 버전 목록
function withImages(body) {
  if (!body || typeof body !== 'object') return body
  const next = { ...body }
  if ('image_url' in next) next.image_url = absolute(next.image_url)
  if (Array.isArray(next.ads)) next.ads = next.ads.map((item) => ({ ...item, image_url: absolute(item.image_url) }))
  if (Array.isArray(next.versions)) next.versions = next.versions.map((item) => ({ ...item, image_url: absolute(item.image_url) }))
  return next
}

// 서버에 묻는다. fallback: 서버가 한국어 문장(detail)을 안 주면 보여 줄 문장
async function call(url, fallback, options = {}) {
  let response
  try {
    response = await fetch(url, options)
  } catch {
    return { ok: false, status: 0, offline: true, message: CONNECTION_ERROR }
  }
  let body = null
  try {
    body = await response.json()
  } catch {
    // 본문이 JSON이 아니면 기본 문장을 쓴다
  }
  if (!response.ok) return { ok: false, status: response.status, message: typeof body?.detail === 'string' ? body.detail : fallback }
  return { ok: true, body: withImages(body) }
}

const postJson = (value) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) })

// ---- 광고 만들기 ----

// 사진과 상품 정보로 광고를 만든다. photo: 사진 파일, form: { productName, unit, price, usageExample, notes, idea }
// 돌려주는 값: { ok: true, adId } 또는 { ok: false, message }
export async function createAd({ photo, form }) {
  const fields = {
    product_name: form.productName.trim(),
    unit: form.unit.trim(),
    price_krw: String(Number(form.price)),
    usage_example: form.usageExample.trim(),
    notes: form.notes.trim(),
    idea: form.idea.trim(),
    designs: String(form.designs ?? 2),
    ratio: form.ratio ?? '1:1',
  }
  if (USE_SAMPLE) return sample.createAd({ photo, fields })
  const data = new FormData()
  data.append('photo', photo)
  for (const [key, value] of Object.entries(fields)) data.append(key, value)
  const result = await call(adUrl('', '/guided'), '광고를 만들지 못했습니다. 다시 시도해 주세요.', { method: 'POST', body: data })
  return result.ok ? { ok: true, adId: result.body?.ad_id } : result
}

// 광고 하나의 상태: { status, stage, queue_position, message, current, image_url, fields, created, editing_plan_id }
export const planProof = (id, number, data) => USE_SAMPLE
  ? sample.planProof(id)
  : call(adUrl(id, `/proofs/${number}/plan`), '글자를 분석하지 못했어요.', postJson(data))
export const proofUrl = (id, number) => adUrl(id, `/proofs/${number}`)
export const advanceAd = (id, data) => (USE_SAMPLE ? sample.advanceAd(id, data)
  : call(adUrl(id, '/advance'), '선택한 단계로 넘어가지 못했어요.', postJson(data)))

export const getAd = (adId) => (USE_SAMPLE ? sample.getAd(adId) : call(adUrl(adId), '광고 상태를 받지 못했습니다.'))

// 만드는 중인 광고를 그만둔다. 이미 끝났으면 409인데, 화면은 무시하고 최신 상태를 보여 주면 된다
export const cancelAd = (adId) => (USE_SAMPLE ? sample.cancelAd(adId) : call(adUrl(adId, '/cancel'), '그만두지 못했습니다.', { method: 'POST' }))

// 다 만든 광고 목록 (최신순): { ads: [{ ad_id, product_name, current, version_count, image_url, updated }] }
export const listAds = () => (USE_SAMPLE ? sample.listAds() : call(adUrl(), '광고 목록을 받지 못했습니다.'))

// ---- 고치기 ----

// 요청을 해석한다 (5~10초). body는 수정 계획
export function planAdEdit(adId, request) {
  if (USE_SAMPLE) return sample.planEdit(adId, request)
  return call(adUrl(adId, '/edit'), '수정 요청을 해석하지 못했습니다. 다시 시도해 주세요.', postJson({ request }))
}

// 되물은 질문에 답한다. answers: clarify 순서대로 고른 보기의 branch
export function answerAdEdit(adId, planId, answers) {
  if (USE_SAMPLE) return sample.answerEdit(adId, planId, answers)
  return call(adUrl(adId, `/edit/${encodeURIComponent(planId)}/answer`), '수정 요청을 해석하지 못했습니다. 다시 시도해 주세요.', postJson({ answers }))
}

// 확인한 계획을 실행한다 (202). 409 문장은 서버 것을 그대로 보여 준다
export function applyAdEdit(adId, planId) {
  if (USE_SAMPLE) return sample.applyEdit(adId, planId)
  return call(adUrl(adId, `/edit/${encodeURIComponent(planId)}/apply`), '고치기를 시작하지 못했습니다. 다시 시도해 주세요.', { method: 'POST' })
}

// 고치기 상태: { status, queue_position, steps, version, image_url, notes, error }
export function getAdEditStatus(adId, planId) {
  if (USE_SAMPLE) return sample.getEdit(adId, planId)
  return call(adUrl(adId, `/edit/${encodeURIComponent(planId)}`), '고치기 상태를 받지 못했습니다.')
}

// ---- 버전 ----

// { current, versions: [{ id, parent, request, notes, created, image_url }] }
export const getAdVersions = (adId) => (USE_SAMPLE ? sample.getVersions(adId) : call(adUrl(adId, '/versions'), '버전 목록을 받지 못했습니다.'))

export function revertAdVersion(adId, version) {
  if (USE_SAMPLE) return sample.revert(adId, version)
  return call(adUrl(adId, '/revert'), '되돌리지 못했습니다. 다시 시도해 주세요.', postJson({ version }))
}

// ---- 내려받기 ----

// 광고 사진을 파일로 저장한다. 서버 주소가 화면 주소와 달라 <a download>만으로는 안 되므로 받아서 저장한다.
// 돌려주는 값: true(저장함) 또는 false(못 받음)
export async function downloadAd(imageUrl, fileName) {
  try {
    const response = await fetch(imageUrl)
    if (!response.ok) return false
    const url = URL.createObjectURL(await response.blob())
    const link = document.createElement('a')
    link.href = url
    link.download = fileName
    document.body.append(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
    return true
  } catch {
    return false
  }
}

// ---- 새로고침해도 이어서 보기 ----

// 만드는 중인 광고는 목록에 안 나오므로, 지금 보고 있는 광고 번호를 브라우저에 적어 둔다 (계약 안건 3)
const LAST_AD_KEY = 'store-sns.lastAd'

export function loadLastAdId() {
  try {
    return localStorage.getItem(LAST_AD_KEY)
  } catch {
    return null
  }
}

export function saveLastAdId(adId) {
  try {
    if (adId) localStorage.setItem(LAST_AD_KEY, adId)
    else localStorage.removeItem(LAST_AD_KEY)
  } catch {
    // 저장이 안 되는 브라우저: 새로고침하면 목록부터 보인다
  }
}

// 만들기·고치기를 시작한 시각을 브라우저에 적어 둔다. 새로고침해도 "몇 초 지남"이 처음부터 다시 세지 않게 한다 (12/9 실서버 확인).
// 서버 시각(created)은 시간대가 없어 어긋날 수 있어 쓰지 않는다. key는 'ad:광고번호' 또는 'plan:수정번호'.
const STARTS_KEY = 'store-sns.adStarts'
const STARTS_LIMIT = 20 // 오래된 것부터 지운다

export function startedAt(key, { fresh = false } = {}) {
  const at = Date.now()
  try {
    const starts = JSON.parse(localStorage.getItem(STARTS_KEY) || '{}')
    if (!fresh && typeof starts[key] === 'number') return starts[key]
    const kept = Object.entries({ ...starts, [key]: at }).sort((a, b) => b[1] - a[1]).slice(0, STARTS_LIMIT)
    localStorage.setItem(STARTS_KEY, JSON.stringify(Object.fromEntries(kept)))
  } catch {
    // 저장이 안 되는 브라우저: 새로고침하면 다시 연 때부터 잰다
  }
  return at
}
