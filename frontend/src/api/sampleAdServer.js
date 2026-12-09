import { drawAdImage } from './sampleImages.js'

// 서버 없이 쓰는 광고 만들기와 광고 고치기(후수정, #74) 예시. 문서(docs/api-spec.md "광고 후수정")의 응답 모양과 순서를 흉내 낸다.
// frontend/.env.local의 VITE_API_URL이 비어 있으면 adApi.js가 이 파일을 쓴다.
//   - 광고 그림은 sampleImages.js가 게시글 사진 위에 제목을 얹어 그린다 ('예시 · 광고' 표시가 붙음)
//   - 고치기 요청은 몇 가지 낱말(크게, 빨갛게, 배경, 밝게 ...)로만 해석한다. 진짜 해석 모델과는 다르다
//   - "예쁘게"처럼 무엇을 고칠지 모르는 요청은 서버처럼 되묻고(clarify), 아무것도 못 찾으면 빈 계획을 돌려준다
//   - 글자 수정은 금방, 사진 수정은 조금 더 오래 걸린다 (실제 서버도 사진 수정이 몇 분 더 걸린다)

const SAMPLE_MS = {
  queue: 600, // 순서 기다리기
  create: 1800, // 광고 만들기
  plan: 900, // 요청 해석 (실제 5~10초)
  text: 1200, // 글자 수정
  image: 3000, // 사진 수정
}

const sampleAds = new Map()
let nextId = 1

// ---- 요청 해석: 테스트에서 바로 부를 수 있게 그림 없이 계획만 만든다 ----

// 낱말 → 수정 하나. change(look)는 고친 뒤의 광고 모습을 만든다
const RULES = [
  { match: /크게|키워|키우/, branch: 'text_size', label: '글자 크기', layer: 'text', summary: '제목을 1.3배로 키웁니다', change: (look) => ({ ...look, headlineScale: (look.headlineScale ?? 1) * 1.3 }) },
  { match: /작게|줄여/, branch: 'text_size', label: '글자 크기', layer: 'text', summary: '제목을 조금 작게 줄입니다', change: (look) => ({ ...look, headlineScale: (look.headlineScale ?? 1) * 0.8 }) },
  { match: /빨갛|빨간|빨강/, branch: 'text_color', label: '글자 색', layer: 'text', summary: '제목을 빨간색으로 바꿉니다', change: (look) => ({ ...look, headlineColor: '#d93a2b' }) },
  { match: /파랗|파란|파랑/, branch: 'text_color', label: '글자 색', layer: 'text', summary: '제목을 파란색으로 바꿉니다', change: (look) => ({ ...look, headlineColor: '#2447c6' }) },
  { match: /바다|해변/, branch: 'image_background', label: '배경', layer: 'image', summary: '배경을 바닷가로 바꿉니다', change: (look) => ({ ...look, background: ['#bfe3f5', '#2d7fb0'] }) },
  { match: /배경/, branch: 'image_background', label: '배경', layer: 'image', summary: '배경을 밝은 단색으로 바꿉니다', change: (look) => ({ ...look, background: ['#fbf3e6', '#e9d6b9'] }) },
  { match: /밝게|환하게/, branch: 'image_color', label: '색감·밝기', layer: 'image', summary: '사진을 조금 더 밝게 합니다', change: (look) => ({ ...look, brightness: (look.brightness ?? 1) * 1.2 }) },
  { match: /어둡게/, branch: 'image_color', label: '색감·밝기', layer: 'image', summary: '사진을 조금 어둡게 합니다', change: (look) => ({ ...look, brightness: (look.brightness ?? 1) * 0.85 }) },
]
const VAGUE = /예쁘게|이쁘게|멋지게|좋게|세련|고급/

// 요청 하나를 해석한다. 서버처럼 사진 수정이 먼저, 글자 수정이 나중
export function planSampleEdit(request) {
  const text = String(request ?? '')
  const seen = new Set()
  const rules = []
  for (const rule of RULES) {
    if (!rule.match.test(text) || seen.has(rule.branch)) continue
    seen.add(rule.branch)
    rules.push(rule)
  }
  rules.sort((a, b) => (a.layer === b.layer ? 0 : a.layer === 'image' ? -1 : 1))
  const clarify = rules.length === 0 && VAGUE.test(text)
    ? [{ question: '어떤 부분을 바꿀까요?', choices: [{ branch: 'image_background', label: '배경' }, { branch: 'text_font', label: '폰트' }] }]
    : []
  return { rules, clarify }
}

// ---- 광고 만들기 ----

// post: 내 피드 게시글 ({ productName, caption, images }). 실제 서버의 보내는 값은 ②번 문서가 나오면 맞춘다
export function createSampleAd(post) {
  const adId = `sample-ad-${nextId++}`
  const headline = post?.productName ? `오늘의 ${post.productName}` : '오늘의 추천'
  sampleAds.set(adId, {
    startedAt: Date.now(),
    photoUrl: post?.images?.[0] ?? null,
    versions: [{ id: 'original', look: { headline }, request: '', notes: [] }],
    current: 'original',
    plans: new Map(),
    images: new Map(),
  })
  return { adId }
}

// 버전 그림은 한 번만 그린다. 사진이 없거나 그리기에 실패하면 사진 그대로
function versionImage(ad, version) {
  if (!ad.images.has(version.id)) {
    const drawn = ad.photoUrl ? drawAdImage(ad.photoUrl, version.look).catch(() => ad.photoUrl) : Promise.resolve(null)
    ad.images.set(version.id, drawn)
  }
  return ad.images.get(version.id)
}

const currentVersion = (ad) => ad.versions.find((version) => version.id === ad.current)

export async function getSampleAd(adId) {
  const ad = sampleAds.get(adId)
  if (!ad) return { ad_id: adId, status: 'failed', error: '광고를 찾을 수 없습니다.' }
  const elapsed = Date.now() - ad.startedAt
  if (elapsed < SAMPLE_MS.queue) return { ad_id: adId, status: 'queued', queue_position: 1, image_url: null, error: null }
  if (elapsed < SAMPLE_MS.queue + SAMPLE_MS.create) return { ad_id: adId, status: 'running', queue_position: null, image_url: null, error: null }
  return { ad_id: adId, status: 'done', queue_position: null, version: ad.current, image_url: await versionImage(ad, currentVersion(ad)), error: null }
}

// ---- 고치기 ----

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function planBody(ad, plan) {
  return {
    plan_id: plan.id,
    status: plan.status,
    request: plan.request,
    base: plan.base,
    steps: plan.rules.map(({ branch, label, layer, summary }) => ({ branch, label, layer, summary, arguments: {} })),
    clarify: plan.clarify,
    queue_position: plan.status === 'queued' ? 1 : null,
    version: plan.version ?? null,
    notes: plan.notes ?? [],
    error: plan.error ?? null,
    image_url: null,
  }
}

// POST /ads/{ad_id}/edit 흉내: { ok: true, body } 또는 { ok: false, status, message }
export async function planSampleAdEdit(adId, request) {
  const ad = sampleAds.get(adId)
  await wait(SAMPLE_MS.plan)
  if (!ad) return { ok: false, status: 404, message: '광고를 찾을 수 없습니다.' }
  const { rules, clarify } = planSampleEdit(request)
  const plan = { id: `plan-${nextId++}`, status: 'planned', request, base: ad.current, rules, clarify }
  ad.plans.set(plan.id, plan)
  return { ok: true, body: planBody(ad, plan) }
}

// POST .../apply 흉내. 서버와 같은 409 문장으로 막는다
export function applySampleAdEdit(adId, planId) {
  const ad = sampleAds.get(adId)
  const plan = ad?.plans.get(planId)
  if (!plan) return { ok: false, status: 404, message: '수정 계획을 찾을 수 없습니다.' }
  if (plan.clarify.length) return { ok: false, status: 409, message: '되물은 질문에 먼저 답해 주세요.' }
  if (!plan.rules.length) return { ok: false, status: 409, message: '고칠 내용을 찾지 못했습니다. 다시 적어 주세요.' }
  if (plan.status !== 'planned') return { ok: false, status: 409, message: '이미 실행한 수정 계획입니다.' }
  if (plan.base !== ad.current) return { ok: false, status: 409, message: '그사이 광고가 바뀌었습니다. 다시 요청해 주세요.' }
  plan.status = 'queued'
  plan.startedAt = Date.now()
  plan.takes = plan.rules.some((rule) => rule.layer === 'image') ? SAMPLE_MS.image : SAMPLE_MS.text
  return { ok: true }
}

// GET .../edit/{plan_id} 흉내. 끝나면 새 버전을 만들고 current를 옮긴다
export async function getSampleAdEdit(adId, planId) {
  const ad = sampleAds.get(adId)
  const plan = ad?.plans.get(planId)
  if (!plan) return { status: 'failed', error: '수정 계획을 찾을 수 없습니다.' }
  if (plan.status === 'queued' || plan.status === 'running') {
    const elapsed = Date.now() - plan.startedAt
    if (elapsed < SAMPLE_MS.queue) plan.status = 'queued'
    else if (elapsed < SAMPLE_MS.queue + plan.takes) plan.status = 'running'
    else {
      const base = currentVersion(ad)
      const version = {
        id: `v${ad.versions.length}`,
        look: plan.rules.reduce((look, rule) => rule.change(look), base.look),
        request: plan.request,
        notes: plan.rules.some((rule) => rule.layer === 'image') ? ['예시 모드라 사진은 색과 밝기만 바뀌어요.'] : [],
      }
      ad.versions.push(version)
      ad.current = version.id
      Object.assign(plan, { status: 'done', version: version.id, notes: version.notes })
    }
  }
  const body = planBody(ad, plan)
  if (plan.status === 'done') body.image_url = await versionImage(ad, ad.versions.find((version) => version.id === plan.version))
  return body
}
