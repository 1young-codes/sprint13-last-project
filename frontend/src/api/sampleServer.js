import { ANGLE_LABELS } from '../anglePresets.js'
import { drawAngleImage, drawUsageImage } from './sampleImages.js'
import { usageItems, usagePhotoItems } from '../postForm.js'

// 서버 없이 쓰는 예시 결과. 문서(docs/api-spec.md)의 응답 모양과 단계 순서를 그대로 흉내 낸다.
// frontend/.env.local의 VITE_API_URL이 비어 있으면 postApi.js가 이 파일을 쓴다.
// 시연 중 서버가 안 될 때의 예비용이기도 해서, 모든 버튼이 실제 서버처럼 동작하게 한다:
//   - 각도 사진과 활용 예시 사진은 sampleImages.js가 올린 사진으로 그린다 ('예시' 표시가 붙음)
//   - 문구는 입력한 값으로만 쓴다. 실제 문구 모델처럼 적지 않은 특징은 지어내지 않는다
//   - 각도를 3개 이상 고르면 마지막 하나는 실패로 보여 준다 (실패 안내 화면 확인용, 시연은 1~2개)
//   - 활용 예시를 여러 개 고르면 서버처럼 항목마다 사진을 한 장씩 그린다 (AD-93, 겹친 항목은 한 번, 10개까지)
//   - 서버가 막는 입력과 요청은 같은 문장으로 막는다 (활용 예시가 비거나 10개 넘음, 고르지 않은 사진 다시 만들기)

const SAMPLE_MS = {
  queue: 800, // 순서 기다리기
  retouch: 600, // 대표 사진 보정
  angle: 1200, // 각도 한 장
  usage: 2000, // 활용 예시 사진 첫 장
  usageExtra: 700, // 활용 예시가 하나 늘 때마다
  texts: 800, // 문구와 해시태그
}
const SAMPLE_REDO_MS = { photo: 1500, caption: 1000, revise: 1200 }
const SAMPLE_PUBLISH_MS = 1200
const SAMPLE_SUGGEST_MS = 600
const FAIL_FROM_ANGLES = 3
const MAX_USAGES = 10

const sampleJobs = new Map()

// 서버(serving/api.py)가 400으로 돌려주는 것과 같은 문장. 화면은 이 문장을 입력 화면 빨간 칸에 보여 준다.
export function createSampleJob({ photo, productName, unit, priceKrw, usageExample, usageSelections = [], usageNote = '', notes, angles }) {
  // 사진을 한 장씩 그릴 활용 예시. 서버와 같은 기준: 메모 전체 1장(쉼표로 안 나눔) + 고른 추천마다 1장, 같은 것은 한 번
  // 메모·추천을 따로 안 보내는 예전 방식만 쉼표로 나눈다
  const usages = usageSelections.length || usageNote.trim() ? usagePhotoItems({ usageSelections, usageNote }) : usageItems(usageExample)
  if (usages.length === 0) throw new Error('활용 예시를 입력해 주세요.') // ",,"처럼 쉼표만 넣었을 때
  if (usages.length > MAX_USAGES) throw new Error(`활용 예시는 ${MAX_USAGES}개까지 고를 수 있습니다.`)
  const jobId = `sample-${Date.now()}`
  sampleJobs.set(jobId, {
    startedAt: Date.now(),
    photoUrl: URL.createObjectURL(photo),
    input: { productName, unit, priceKrw, usageExample: usages.join(', '), notes: notes.trim().replace(/[.!\s]+$/, '') },
    angles,
    usages,
    versions: {}, // 사진 key → 다시 만든 횟수 (처음은 1)
    captions: {}, // 게시글 → 다시 쓴 문구
    images: new Map(), // 그린 그림 주소 (key·version → Promise<주소>)
    redo: null,
  })
  return { jobId }
}

// 같은 사진은 한 번만 그린다
function image(job, key, draw) {
  const version = job.versions[key] ?? 1
  const cacheKey = `${key}#${version}`
  if (!job.images.has(cacheKey)) job.images.set(cacheKey, draw(version).catch(() => job.photoUrl))
  return job.images.get(cacheKey)
}

const angleImage = (job, angle) =>
  image(job, `angle:${angle}`, (version) => drawAngleImage(job.photoUrl, angle, ANGLE_LABELS[angle] ?? angle, version))
const usageImage = (job, usage) => image(job, `usage:${usage}`, (version) => drawUsageImage(job.photoUrl, usage, version))

// ---- 문구: 입력한 값만 쓴다 ----

const won = (price) => `${Number(price).toLocaleString('ko-KR')}원`
const tag = (text) => `#${String(text).replace(/[\s#]/g, '')}`

function captionOf(job, post) {
  if (job.captions[post]) return job.captions[post]
  const { productName, unit, priceKrw, usageExample, notes } = job.input
  if (post === 'product_photo') return `${notes || `${productName}입니다`}. ${unit}당 ${won(priceKrw)}`
  return `${productName}, ${usageExample}에도 잘 어울려요. ${unit}당 ${won(priceKrw)}`
}

function hashtagsOf(job, post) {
  const { productName, usageExample } = job.input
  // 활용 예시를 여러 개 고르면 앞의 세 개까지 해시태그로 쓴다 ("#회,구이"처럼 붙지 않게)
  const usages = usageItems(usageExample).slice(0, 3)
  return post === 'product_photo' ? [tag(productName), '#동네가게', '#오늘의추천'] : [...usages.map(tag), tag(productName), '#일상']
}

// 문구 고치기와 수정 요청: 요청에 "짧게"가 있으면 짧게, "친근"이 있으면 말투를 부드럽게, 아니면 순서만 바꿔 다시 쓴다
function rewrite(job, post, request = '') {
  const { productName, unit, priceKrw, usageExample, notes } = job.input
  const price = `${unit} ${won(priceKrw)}`
  if (request.includes('짧')) return post === 'product_photo' ? `${productName}, ${price}` : `${usageExample}엔 ${productName}`
  const friendly = request.includes('친근')
  if (post === 'product_photo') {
    const body = notes || `오늘도 ${productName} 준비했어요`
    return friendly ? `${body} 😊 ${price}이에요!` : `${price}. ${body}.`
  }
  return friendly ? `${usageExample}에 ${productName} 어떠세요? 😊 ${price}이에요!` : `${usageExample}에 딱 맞는 ${productName}. ${price}.`
}

// ---- 상태 묻기 ----

export async function getSampleJob(jobId) {
  const job = sampleJobs.get(jobId)
  if (!job) return { status: 'failed', message: '작업을 찾을 수 없습니다.' }
  if (job.cancelled) return { job_id: jobId, status: 'cancelled', message: '그만둔 작업입니다.', stage: null, product_photo: null, usage_example: null }
  finishRedo(job)

  const elapsed = Date.now() - job.startedAt
  const base = { job_id: jobId, message: '', stage: null, usage_photo: true, queue_position: null }
  if (elapsed < SAMPLE_MS.queue) return { ...base, status: 'queued', queue_position: 1, product_photo: null, usage_example: null }

  // 단계가 끝나는 시각 (작업 시작부터)
  const anglesFrom = SAMPLE_MS.queue + SAMPLE_MS.retouch
  const usageFrom = anglesFrom + job.angles.length * SAMPLE_MS.angle
  const textsFrom = usageFrom + SAMPLE_MS.usage + Math.max(0, job.usages.length - 1) * SAMPLE_MS.usageExtra
  const readyAt = textsFrom + SAMPLE_MS.texts

  const done = Math.max(0, Math.min(job.angles.length, Math.floor((elapsed - anglesFrom) / SAMPLE_MS.angle)))
  const angleImages = await Promise.all(
    job.angles.slice(0, done).map(async (angle, index) => {
      const failed = job.angles.length >= FAIL_FROM_ANGLES && index === job.angles.length - 1
      return failed
        ? { angle, image_url: null, error: '이 각도는 만들지 못했습니다.' }
        : { angle, image_url: await angleImage(job, angle), error: null }
    }),
  )
  const ready = elapsed >= readyAt
  const product = {
    image_url: job.photoUrl, // 대표 사진은 보정만 하므로 예시에서는 원본 그대로
    angle_images: angleImages,
    caption: ready ? captionOf(job, 'product_photo') : '',
    hashtags: ready ? hashtagsOf(job, 'product_photo') : [],
    error: null,
  }
  if (!ready) {
    const stage = elapsed < anglesFrom ? 'retouch' : elapsed < usageFrom ? 'angles' : elapsed < textsFrom ? 'usage_photo' : 'texts'
    return { ...base, status: 'running', stage, product_photo: product, usage_example: null }
  }

  // 서버처럼 고른 활용 예시마다 한 장, image_url은 그중 첫 장
  const usageImages = await Promise.all(
    job.usages.map(async (usage) => ({ usage, image_url: await usageImage(job, usage), error: null })),
  )
  const result = {
    ...base,
    status: 'ready',
    product_photo: product,
    usage_example: {
      image_url: usageImages[0]?.image_url ?? null,
      usage_images: usageImages,
      caption: captionOf(job, 'usage_example'),
      hashtags: hashtagsOf(job, 'usage_example'),
      error: null,
    },
  }
  if (!job.redo) return result

  // 서버처럼 다시 만드는 동안에도 이전 결과는 그대로 두고, 상태와 단계만 바꾼다
  const { kind, post } = job.redo
  return { ...result, status: 'running', stage: kind !== 'photo' ? 'texts' : post === 'usage_example' ? 'usage_photo' : 'angles' }
}

// ---- 다시 만들기 ----

// 끝난 다시 만들기를 결과에 반영한다
function finishRedo(job) {
  if (!job.redo || Date.now() < job.redo.doneAt) return
  const { kind, post, angle, request } = job.redo
  if (kind === 'photo') {
    // 활용 예시는 angle에 다시 만들 활용 예시 이름이 온다. 없으면 서버처럼 첫 활용 예시
    const key = post === 'usage_example' ? `usage:${angle ?? job.usages[0]}` : `angle:${angle}`
    job.versions[key] = (job.versions[key] ?? 1) + 1
  }
  const posts = kind === 'revise' ? ['product_photo', 'usage_example'] : kind === 'caption' ? [post] : []
  for (const name of posts) job.captions[name] = rewrite(job, name, request)
  job.redo = null
}

// 다시 만들기 요청. sample: { kind: 'photo' | 'caption' | 'revise', post, angle, request }
export function sendSampleRedo(jobId, sample) {
  const job = sampleJobs.get(jobId)
  if (!job) return { ok: false, status: 404, message: '작업을 찾을 수 없습니다.' }
  // 서버처럼 처음에 고른 각도와 활용 예시만 다시 만들 수 있다 (활용 예시는 이름이 없으면 첫 활용 예시)
  const unknown = sample.kind === 'photo' && (sample.post === 'product_photo'
    ? !job.angles.includes(sample.angle)
    : sample.angle != null && !job.usages.includes(sample.angle))
  if (unknown) return { ok: false, status: 422, message: '어느 사진을 다시 만들지 알 수 없습니다.' }
  finishRedo(job)
  if (job.redo) return { ok: false, status: 409, message: '지금 만드는 중이라 끝난 뒤에 다시 만들 수 있습니다.' }
  job.redo = { ...sample, doneAt: Date.now() + SAMPLE_REDO_MS[sample.kind] }
  return { ok: true }
}

// ---- 그만두기 ----

// 서버처럼: 새 작업은 cancelled, 다시 만들기는 이전 결과를 둔 ready. 이미 끝난 작업은 409
export function cancelSampleJob(jobId) {
  const job = sampleJobs.get(jobId)
  if (!job) return { ok: false, status: 404 }
  finishRedo(job)
  if (job.redo) {
    job.redo = null
    return { ok: true }
  }
  const readyAt = SAMPLE_MS.queue + SAMPLE_MS.retouch + job.angles.length * SAMPLE_MS.angle + SAMPLE_MS.usage + SAMPLE_MS.texts
  if (job.cancelled || Date.now() - job.startedAt >= readyAt) return { ok: false, status: 409 }
  job.cancelled = true
  return { ok: true }
}

// ---- 게시: 실제로 올리지 않는다 ----

export function publishSample(jobId, post, angles = []) {
  const job = sampleJobs.get(jobId)
  return new Promise((resolve) => {
    setTimeout(() => {
      if (!job) resolve({ ok: false, status: 404, message: '없는 작업 번호입니다.' })
      else resolve({ ok: true, permalink: null })
    }, SAMPLE_PUBLISH_MS * (1 + angles.length))
  })
}

// ---- 활용 예시 추천 ----

const SAMPLE_SUGGESTIONS = [
  {
    match: /빵|케이크|쿠키|베이글|크루아상|디저트|떡|과자/,
    list: [
      { name: '브런치', reason: '커피 한 잔과 함께 가볍게 즐기는 주말 아침에 어울립니다.' },
      { name: '오후 간식', reason: '출출한 오후에 하나씩 꺼내 먹기 좋습니다.' },
      { name: '선물 포장', reason: '예쁘게 담아 가까운 사람에게 건네기 좋습니다.' },
    ],
  },
  {
    match: /고기|생선|도미|고등어|새우|조개|오징어|소|돼지|닭/,
    list: [
      { name: '구이', reason: '간단한 반찬이나 술안주로 잘 어울립니다.' },
      { name: '찜', reason: '가족 저녁 식탁에 올리기 좋습니다.' },
      { name: '탕', reason: '쌀쌀한 날 따뜻하게 끓여 먹기 좋습니다.' },
    ],
  },
]
const DEFAULT_SUGGESTIONS = [
  { name: '선물', reason: '가까운 사람에게 마음을 전하기 좋습니다.' },
  { name: '일상 속 활용', reason: '매일 쓰는 자리에서 자연스럽게 보여 주기 좋습니다.' },
  { name: '함께 즐기기', reason: '가족이나 친구와 나누는 모습을 보여 주기 좋습니다.' },
]

export function getSampleSuggestions(name, signal) {
  const list = SAMPLE_SUGGESTIONS.find((group) => group.match.test(name))?.list ?? DEFAULT_SUGGESTIONS
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(list), SAMPLE_SUGGEST_MS)
    signal?.addEventListener('abort', () => {
      clearTimeout(timer)
      resolve([])
    })
  })
}
