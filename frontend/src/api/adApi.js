import { API_URL, USE_SAMPLE, absolute } from './postApi.js'
import { applySampleAdEdit, createSampleAd, getSampleAd, getSampleAdEdit, planSampleAdEdit } from './sampleAdServer.js'

// 광고 만들기와 광고 고치기(후수정, #74) 서버와 주고받는 부분. 주소와 값은 docs/api-spec.md "광고 후수정"을 따른다.
//
// 고치기 흐름 (문서):
// 1. 요청을 보내 해석(수정 계획)을 받는다. 5~10초
// 2. 계획을 사장님께 보여 주고, 확인하면 실행한다 (202). 게시글 만들기와 같은 줄에 선다
// 3. done 또는 failed까지 2초마다 상태를 묻는다
//
// 광고 만들기(createAd, getAd)는 아직 서버 주소가 없다 (②번, 민기님·상훈님 문서 대기).
// 지금은 예시 모드로만 동작하고, 실제 서버 주소와 값은 문서가 나오면 맞춘다.
//
// 이 파일의 함수는 예외를 내지 않는다. 실패하면 { ok: false, message }를 돌려준다.
// 상태를 묻다가 연결이 끊기면 status: 'offline'을 돌려준다. 화면은 몇 번 더 물어본 뒤 실패로 본다.

const CONNECTION_ERROR = '서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.'
const NOT_READY = '광고 만들기는 아직 서버에 준비되지 않았습니다.'

async function detail(response, fallback) {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // 본문이 JSON이 아니면 기본 문장을 쓴다
  }
  return fallback
}

const adUrl = (adId, path = '') => `${API_URL}/ads/${encodeURIComponent(adId)}${path}`

// 상태 응답의 그림 주소를 서버 주소 뒤에 붙인다
function withAbsoluteImage(body) {
  return body ? { ...body, image_url: absolute(body.image_url) } : body
}

// ---- 광고 만들기 (② 문서 대기) ----

// 게시글로 광고를 만든다. post: 내 피드 게시글. 돌려주는 값: { ok: true, adId } 또는 { ok: false, message }
export async function createAd(post) {
  if (USE_SAMPLE) return { ok: true, ...createSampleAd(post) }
  return { ok: false, message: NOT_READY }
}

// 광고 만들기 상태: { status, queue_position, image_url, error }
export async function getAd(adId) {
  if (USE_SAMPLE) return getSampleAd(adId)
  try {
    const response = await fetch(adUrl(adId))
    if (!response.ok) return { status: 'failed', error: await detail(response, NOT_READY) }
    return withAbsoluteImage(await response.json())
  } catch {
    return { status: 'offline', error: CONNECTION_ERROR }
  }
}

// ---- 고치기 (#74) ----

// 요청을 해석한다. 돌려주는 값: { ok: true, body } (body는 문서의 수정 계획) 또는 { ok: false, message }
export async function planAdEdit(adId, request) {
  if (USE_SAMPLE) return planSampleAdEdit(adId, request)
  try {
    const response = await fetch(adUrl(adId, '/edit'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request }),
    })
    if (!response.ok) return { ok: false, status: response.status, message: await detail(response, '요청을 이해하지 못했습니다. 다시 적어 주세요.') }
    return { ok: true, body: await response.json() }
  } catch {
    return { ok: false, message: CONNECTION_ERROR }
  }
}

// 확인한 계획을 실행한다. 돌려주는 값: { ok: true } 또는 { ok: false, status, message } (409 문장은 서버 것을 그대로)
export async function applyAdEdit(adId, planId) {
  if (USE_SAMPLE) return applySampleAdEdit(adId, planId)
  try {
    const response = await fetch(adUrl(adId, `/edit/${encodeURIComponent(planId)}/apply`), { method: 'POST' })
    if (!response.ok) return { ok: false, status: response.status, message: await detail(response, '고치기를 시작하지 못했습니다. 다시 시도해 주세요.') }
    return { ok: true }
  } catch {
    return { ok: false, message: CONNECTION_ERROR }
  }
}

// 고치기 상태: { status, queue_position, version, image_url, notes, error }
export async function getAdEdit(adId, planId) {
  if (USE_SAMPLE) return withAbsoluteImage(await getSampleAdEdit(adId, planId))
  try {
    const response = await fetch(adUrl(adId, `/edit/${encodeURIComponent(planId)}`))
    if (!response.ok) return { status: 'failed', error: await detail(response, '고치기 상태를 받지 못했습니다.') }
    return withAbsoluteImage(await response.json())
  } catch {
    return { status: 'offline', error: CONNECTION_ERROR }
  }
}
