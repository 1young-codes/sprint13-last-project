import { readSuggestions } from '../postForm.js'
import { cancelSampleJob, createSampleJob, getSampleJob, getSampleSuggestions, publishSample, sendSampleRedo } from './sampleServer.js'

// 게시글 만들기 서버와 주고받는 부분. 주소와 값은 docs/api-spec.md를 따른다.
//
// 흐름:
// 1. 사진과 입력을 보내면 작업 번호(job_id)를 받는다.
// 2. 작업 번호로 상태를 묻는다: queued(대기) / running(만드는 중) / ready(완료) / failed(실패)
// 3. running부터 product_photo가 들어 있고, 각도 사진(angle_images)은 끝난 것부터 하나씩 늘어난다.
//    usage_example은 ready일 때만 들어 있다.
//
// 서버 주소는 frontend/.env.local의 VITE_API_URL로 정한다 (예: http://localhost:8003).
// 비워 두면 서버 없이 문서 모양 그대로의 예시 결과를 돌려준다 (sampleServer.js).

export const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
export const USE_SAMPLE = API_URL === ''

// 문서: 상태는 2초마다 묻는다. 예시 결과는 빨리 보려고 짧게 묻는다.
export const POLL_MS = USE_SAMPLE ? 500 : 2000
const POLL_RETRIES = 3 // 상태를 묻다가 연결이 끊기면 다시 물어보는 횟수

const CONNECTION_ERROR = '서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.'

// 서버가 돌려준 이미지 주소(/jobs/..., 광고는 /ads/...)를 서버 주소 뒤에 붙인다. 광고 화면(adApi.js)도 같이 쓴다.
export function absolute(url) {
  if (!url || USE_SAMPLE) return url
  return `${API_URL}${url}`
}

function withAbsoluteUrls(post) {
  if (!post) return post
  return {
    ...post,
    image_url: absolute(post.image_url),
    angle_images: post.angle_images?.map((item) => ({ ...item, image_url: absolute(item.image_url) })),
    // 활용 예시마다 만든 사진 목록(AD-93). 빠뜨리면 결과 화면과 내 피드에서 사진이 깨진다
    usage_images: post.usage_images?.map((item) => ({ ...item, image_url: absolute(item.image_url) })),
  }
}

// 서버가 돌려준 한국어 문장(detail)을 꺼낸다. 없으면 기본 문장.
async function errorMessage(response) {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // 본문이 JSON이 아니면 기본 문장을 쓴다
  }
  return '게시글을 만들지 못했습니다. 다시 시도해 주세요.'
}

// 보내는 값 (문구 생성 함수 generate_product_captions의 입력과 같다)
//   photo: 사진 파일, productName: 품목, unit: 단위, priceKrw: 가격(0보다 큰 정수),
//   usageExample: 활용 예시, notes: 기타(선택), angles: 고른 각도 id 목록(비면 원본 각도 그대로)
// 돌려주는 값: { jobId }. 입력이 잘못되면 서버의 한국어 문장을 담은 Error를 던진다.
export async function createPostJob({
  photo, productName, unit, priceKrw, usageExample, usageSelections = [], usageNote = '', notes = '', tone = '', angles = [],
}) {
  if (USE_SAMPLE) return createSampleJob({ photo, productName, unit, priceKrw, usageExample, usageSelections, usageNote, notes, angles })

  const form = new FormData()
  form.append('photo', photo)
  form.append('product_name', productName)
  form.append('unit', unit)
  form.append('price_krw', String(priceKrw))
  form.append('usage_example', usageExample)
  usageSelections.forEach((label) => form.append('usage_selections', label))
  if (usageNote) form.append('usage_note', usageNote)
  form.append('notes', notes)
  if (tone) form.append('tone', tone)
  angles.forEach((angle) => form.append('angles', angle))

  let response
  try {
    response = await fetch(`${API_URL}/jobs`, { method: 'POST', body: form })
  } catch {
    throw new Error(CONNECTION_ERROR)
  }
  if (!response.ok) throw new Error(await errorMessage(response))
  const { job_id: jobId } = await response.json()
  return { jobId }
}

// 돌려주는 값: 문서의 GET /jobs/{job_id} 응답. 이미지 주소는 바로 <img src>에 넣을 수 있게 바꿔 둔다.
export async function getPostJob(jobId) {
  if (USE_SAMPLE) return getSampleJob(jobId)

  // 연결이 잠깐 끊겨도 서버에서는 작업이 계속 돌고 있으므로, 몇 번 더 물어본 뒤에 실패로 본다.
  let response
  for (let attempt = 0; ; attempt += 1) {
    try {
      response = await fetch(`${API_URL}/jobs/${encodeURIComponent(jobId)}`)
      if (response.status < 500 || attempt >= POLL_RETRIES) break
    } catch {
      if (attempt >= POLL_RETRIES) return { status: 'failed', message: CONNECTION_ERROR }
    }
    await new Promise((resolve) => setTimeout(resolve, POLL_MS))
  }
  if (response.status === 404) {
    return { status: 'failed', message: '작업을 찾을 수 없습니다. 서버가 다시 켜졌을 수 있습니다.' }
  }
  if (!response.ok) return { status: 'failed', message: await errorMessage(response) }

  const job = await response.json()
  return {
    ...job,
    product_photo: withAbsoluteUrls(job.product_photo),
    usage_example: withAbsoluteUrls(job.usage_example),
  }
}

// ---- 활용 예시 추천 (문서의 GET /usage-suggestions) ----

const SUGGEST_TIMEOUT_MS = 25000 // 이보다 늦으면 추천 없이 직접 입력만 보여 준다 (12/1 실제 서버, 이유 포함 13.9~18.4초)

// 품목 이름으로 활용 예시 후보(최대 3개)를 [{ name, reason }]으로 받는다. 실패하거나 늦으면 빈 목록. 예외를 내지 않는다.
//   reason: 추천 이유(#44). 이유가 없는 후보는 빈 문자열
//   signal: 품목을 다시 바꿔서 이전 요청이 필요 없어지면 취소할 때 쓴다
// 만들던 작업 그만두기 (문서의 POST /jobs/{job_id}/cancel, AD-95). "이전"으로 돌아갈 때 부른다.
// 서버가 지금 단계를 마치고 멈추므로 답을 기다리지 않아도 된다. 이미 끝났거나(409) 연결이 안 돼도 화면은 그대로 입력으로 간다.
//   돌려주는 값: { ok: true } 또는 { ok: false, status }. 예외를 내지 않는다.
export async function cancelPostJob(jobId) {
  if (USE_SAMPLE) return cancelSampleJob(jobId)
  try {
    const response = await fetch(`${API_URL}/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
    return response.ok ? { ok: true } : { ok: false, status: response.status }
  } catch {
    return { ok: false, status: 0 }
  }
}

export async function getUsageSuggestions(productName, { signal } = {}) {
  const name = productName.trim()
  if (!name) return []
  if (USE_SAMPLE) return getSampleSuggestions(name, signal)

  const timeout = AbortSignal.timeout(SUGGEST_TIMEOUT_MS)
  const both = signal ? AbortSignal.any([signal, timeout]) : timeout
  try {
    const response = await fetch(`${API_URL}/usage-suggestions?product_name=${encodeURIComponent(name)}`, { signal: both })
    if (!response.ok) return []
    return readSuggestions(await response.json())
  } catch {
    return []
  }
}

// ---- 인스타그램 게시 (문서의 POST /jobs/{job_id}/publish, 원영님 #37) ----

// 서버가 사진을 올리고 인스타그램이 가져갈 때까지 기다린다. 12/2 실측(원영님 #54): 한 장 18.5초, 두 장 약 30초(세로 30.1초, 가로 29.7초).
// 사진 한 장마다 약 12초씩 늘어서, 120초에 각도 사진 한 장마다 30초를 더하면 열 장(약 2분 예상)이어도 넉넉하다.
const PUBLISH_TIMEOUT_MS = 120000
const PUBLISH_TIMEOUT_PER_ANGLE_MS = 30000

// 게시글 하나를 인스타그램에 올린다. post: 'product_photo' 또는 'usage_example'
//   angles: 제품 소개에서 대표 사진 뒤에 붙일 각도 이름 목록. 있으면 옆으로 넘겨 보는 여러 장 게시글로 올라간다(#51)
// 돌려주는 값: { ok: true, permalink } 또는 { ok: false, status, message }. 예외를 내지 않는다.
//   permalink: 올라간 게시물 주소. 올라갔지만 주소를 못 받으면 null (원영님 안내)
export async function publishPost(jobId, post, angles = []) {
  if (USE_SAMPLE) return publishSample(jobId, post, angles)
  try {
    const response = await fetch(`${API_URL}/jobs/${encodeURIComponent(jobId)}/publish`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(angles.length > 0 ? { post, angles } : { post }),
      signal: AbortSignal.timeout(PUBLISH_TIMEOUT_MS + angles.length * PUBLISH_TIMEOUT_PER_ANGLE_MS),
    })
    if (!response.ok) {
      const message = await publishErrorMessage(response)
      // 서버는 올렸는데 화면이 답을 못 받고 다시 누르면 409 "이미 인스타그램에 올렸거나 올리는 중"이 온다(#41 상훈님 의견).
      // 두 번 올라가지 않으니 올라간 것으로 본다. 게시물 주소는 모르니 링크만 숨긴다.
      if (response.status === 409 && message.includes('이미')) return { ok: true, permalink: null, already: true }
      return { ok: false, status: response.status, message }
    }
    const body = await response.json()
    return { ok: true, permalink: typeof body.permalink === 'string' && body.permalink ? body.permalink : null }
  } catch {
    return { ok: false, status: 0, message: '인스타그램에 올리지 못했습니다. 연결을 확인하고 다시 눌러 주세요.' }
  }
}

async function publishErrorMessage(response) {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // 본문이 JSON이 아니면 기본 문장을 쓴다
  }
  return '인스타그램에 올리지 못했습니다. 다시 눌러 주세요.'
}

// ---- 다시 만들기 (사진 다시 만들기, 문구 고치기, 수정 요청) ----
// 이미 만든 작업(job_id)의 일부만 다시 만든다. 화면은 다시 만드는 동안 지금처럼 2초마다 상태를 묻는다.
// 주소와 값은 docs/api-spec.md "다시 만들기"(#43)를 따른다. 다시 만드는 동안에도 이전 결과는 그대로 들어 있고,
// 실패하면 이전 결과를 두고 작업의 redo_error에 이유가 온다.
//   돌려주는 값: { ok: true } 또는 { ok: false, status, message }. 예외를 내지 않는다.

// 사진 다시 만들기. post: 'product_photo' | 'usage_example', angle: 각도 id (제품 소개일 때 꼭 필요, 대표 사진은 다시 만들 수 없다)
//   활용 예시는 angle에 다시 만들 활용 예시 이름을 담는다 (없으면 서버가 첫 활용 예시를 다시 만든다)
export function redoPhoto(jobId, { post, angle = null }) {
  const body = post === 'usage_example' ? (angle ? { post, usage: angle } : { post }) : { post, angle }
  return sendRedo(jobId, 'redo/photo', body, { kind: 'photo', post, angle })
}

// 문구 고치기 (게시글 하나). request: 사장님이 적은 요청 (비우면 같은 조건으로 다시 씀)
export function rewriteCaption(jobId, { post, request = '' }) {
  return sendRedo(jobId, 'redo/caption', captionBody(post, request), { kind: 'caption', post, request })
}

// 수정 요청 (두 게시글 문구에 함께 반영)
export function reviseCaptions(jobId, request) {
  return sendRedo(jobId, 'redo/caption', captionBody('both', request), { kind: 'revise', request })
}

// 요청은 있을 때만 보낸다 (없으면 같은 상품 정보로 새로 씀, 200자 이하)
function captionBody(post, request) {
  const text = request.trim().slice(0, 200)
  return text ? { post, request: text } : { post }
}

async function sendRedo(jobId, path, body, sample) {
  if (USE_SAMPLE) return sendSampleRedo(jobId, sample)
  try {
    const response = await fetch(`${API_URL}/jobs/${encodeURIComponent(jobId)}/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (response.ok) return { ok: true }
    return { ok: false, status: response.status, message: await errorMessage(response) }
  } catch {
    return { ok: false, status: 0, message: CONNECTION_ERROR }
  }
}
