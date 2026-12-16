import { drawAdImage, shrinkPhoto } from './sampleImages.js'

// 서버 없이 쓰는 광고 만들기·고치기(후수정, #74) 예시. 계약 문서(docs/ad-post-edit-integration-contract.md, #80)의 응답 모양과 순서를 흉내 낸다.
// frontend/.env.local의 VITE_API_URL이 비어 있으면 adApi.js가 이 파일을 쓴다. 돌려주는 값은 adApi.js와 같은 { ok, body } 모양이다.
//   - 광고 그림은 sampleImages.js가 올린 사진 위에 제목과 품목·가격을 얹어 그린다 ('예시 · 광고' 표시가 붙음)
//   - 만들기: awaiting(슬로건과 글자 승인) → queued(앞에 1개 → 0개) → running(brief → scene → typeset → compose) → ready. 품목에 "오류"를 넣으면 실패
//   - 고치기 요청은 몇 가지 낱말로만 해석한다. "예쁘게", "느낌"처럼 막연하면 되묻는다(clarify). 요청에 "오류"를 넣으면 실패
//   - 글자와 색감·밝기 수정은 금방, 배경·조명 같은 사진 수정은 조금 더 오래 걸린다
//   - 새로고침해도 이어서 볼 수 있게 광고 기록을 브라우저(sessionStorage)에 적어 둔다. 창을 닫으면 사라진다

const SAMPLE_MS = {
  queue: 1000, // 순서 기다리기 (앞 절반은 앞에 1개, 뒤 절반은 0개)
  stage: 700, // 만들기 단계 하나
  cancel: 800, // 만드는 중 그만두기가 끝나기까지 (실제는 모델 복구 50초)
  plan: 900, // 요청 해석 (실제 5~10초)
  editQueue: 600,
  fast: 1200, // 글자, 색감·밝기 수정
  slow: 3000, // 사진 수정
}
const STAGES = ['brief', 'scene', 'typeset', 'compose']
const STORAGE_KEY = 'store-sns.sampleAds'

// ---- 요청 해석: 테스트에서 바로 부를 수 있게 그림 없이 계획만 만든다 ----

// 낱말 → 수정 하나. change(look)는 고친 뒤의 광고 모습을 만든다
const RULES = {
  bigger: { match: /크게|키워|키우/, branch: 'text_size', label: '글자 크기', layer: 'text', summary: '제목을 1.3배로 키웁니다', change: (look) => ({ ...look, headlineScale: (look.headlineScale ?? 1) * 1.3 }) },
  smaller: { match: /작게|줄여/, branch: 'text_size', label: '글자 크기', layer: 'text', summary: '제목을 조금 작게 줄입니다', change: (look) => ({ ...look, headlineScale: (look.headlineScale ?? 1) * 0.8 }) },
  red: { match: /빨갛|빨간|빨강/, branch: 'text_color', label: '글자 색', layer: 'text', summary: '제목을 빨간색으로 바꿉니다', change: (look) => ({ ...look, headlineColor: '#d93a2b' }) },
  blue: { match: /파랗|파란|파랑/, branch: 'text_color', label: '글자 색', layer: 'text', summary: '제목을 파란색으로 바꿉니다', change: (look) => ({ ...look, headlineColor: '#2447c6' }) },
  font: { match: /폰트|글씨체|서체/, branch: 'text_font', label: '폰트', layer: 'text', summary: '제목 폰트를 부드러운 명조 느낌으로 바꿉니다', change: (look) => ({ ...look, headlineFont: 'serif' }) },
  sea: { match: /바다|해변/, branch: 'image_background', label: '배경', layer: 'image', summary: '배경을 바닷가로 바꿉니다', change: (look) => ({ ...look, background: ['#bfe3f5', '#2d7fb0'] }) },
  plain: { match: /배경/, branch: 'image_background', label: '배경', layer: 'image', summary: '배경을 밝은 단색으로 바꿉니다', change: (look) => ({ ...look, background: ['#fbf3e6', '#e9d6b9'] }) },
  bright: { match: /밝게|환하게/, branch: 'image_tone', label: '색감·밝기', layer: 'image', summary: '사진을 조금 더 밝게 합니다', change: (look) => ({ ...look, brightness: (look.brightness ?? 1) * 1.2 }) },
  dark: { match: /어둡게/, branch: 'image_tone', label: '색감·밝기', layer: 'image', summary: '사진을 조금 어둡게 합니다', change: (look) => ({ ...look, brightness: (look.brightness ?? 1) * 0.85 }) },
  light: { match: /조명/, branch: 'image_lighting', label: '조명', layer: 'image', summary: '따뜻한 조명을 더합니다', change: (look) => ({ ...look, warm: true }) },
}
// 되물음에서 보기를 고르면 쓰는 수정
const ANSWER_RULE = { image_tone: 'bright', text_font: 'font', image_lighting: 'light', image_background: 'plain' }
const VAGUE = /예쁘게|이쁘게|멋지게|좋게|세련|고급|느낌|분위기/
const CLARIFY = {
  question: '어떤 부분을 바꿀까요?',
  choices: [
    { branch: 'image_tone', label: '색감·밝기' },
    { branch: 'text_font', label: '폰트' },
    { branch: 'image_lighting', label: '조명' },
  ],
}

// 사진 수정이 먼저, 글자 수정이 나중 (서버와 같은 실행 순서)
const byLayer = (keys) => [...keys].sort((a, b) => (RULES[a].layer === RULES[b].layer ? 0 : RULES[a].layer === 'image' ? -1 : 1))

// 요청 하나를 해석한다. 같은 종류(branch)는 한 번만. 막연한 말이 있으면 확정한 것과 함께 되묻는다
export function planSampleEdit(request) {
  const text = String(request ?? '')
  const seen = new Set()
  const keys = []
  for (const [key, rule] of Object.entries(RULES)) {
    if (!rule.match.test(text) || seen.has(rule.branch)) continue
    seen.add(rule.branch)
    keys.push(key)
  }
  return { keys: byLayer(keys), rules: byLayer(keys).map((key) => RULES[key]), clarify: VAGUE.test(text) ? [CLARIFY] : [] }
}

// ---- 기록: 새로고침해도 남게 브라우저에 적는다 ----

function load() {
  try {
    return JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? '{}')
  } catch {
    return {}
  }
}
const ads = typeof sessionStorage === 'undefined' ? {} : load()

function save() {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(ads))
  } catch {
    // 저장 공간이 꽉 차면 이번 방문 동안만 남는다
  }
}

const images = new Map() // 버전 그림은 한 번만 그린다 (새로고침하면 다시 그림)
function versionImage(ad, versionId) {
  const key = `${ad.id}:${versionId}`
  if (!images.has(key)) {
    const version = ad.versions.find((item) => item.id === versionId)
    images.set(key, drawAdImage(ad.photo, version.look).catch(() => ad.photo))
  }
  return images.get(key)
}

const ok = (body) => ({ ok: true, body })
const no = (status, message) => ({ ok: false, status, message })
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const iso = (ms) => new Date(ms).toISOString().slice(0, 19)
const priceText = (price) => `${Number(price).toLocaleString('ko-KR')}원`

// 시간이 지난 만큼 상태를 넘긴다 (만들기, 그만두기, 고치기)
function advance(ad) {
  const now = Date.now()
  if (ad.status === 'creating') {
    const end = ad.createdAt + SAMPLE_MS.queue + SAMPLE_MS.stage * STAGES.length
    if (ad.cancelAt && now >= ad.cancelAt) ad.status = 'cancelled'
    else if (now >= end) ad.status = /오류/.test(ad.fields.product_name) ? 'failed' : 'ready'
  }
  for (const plan of Object.values(ad.plans)) {
    if (plan.status !== 'queued' && plan.status !== 'running') continue
    const elapsed = now - plan.startedAt
    if (elapsed < SAMPLE_MS.editQueue) continue
    if (elapsed < SAMPLE_MS.editQueue + plan.takes) {
      plan.status = 'running'
      continue
    }
    if (/오류/.test(plan.request)) {
      Object.assign(plan, { status: 'failed', error: '광고를 고치지 못했습니다. 이전 광고는 그대로입니다.' })
      continue
    }
    const base = ad.versions.find((item) => item.id === ad.current)
    const notes = plan.keys.some((key) => RULES[key].layer === 'image' && RULES[key].branch !== 'image_tone') ? ['예시 모드라 사진은 색과 밝기만 바뀌어요.'] : []
    const version = { id: `v${ad.versions.length}`, parent: ad.current, request: plan.request, notes, created: now, look: plan.keys.reduce((look, key) => RULES[key].change(look), base.look) }
    ad.versions.push(version)
    ad.current = version.id
    Object.assign(plan, { status: 'done', version: version.id, notes })
  }
  save()
}

function createStatus(ad) {
  if (ad.status !== 'creating') return { status: ad.status, stage: null, queue_position: null }
  const elapsed = Date.now() - ad.createdAt
  if (ad.cancelAt || elapsed >= SAMPLE_MS.queue) {
    const index = Math.min(STAGES.length - 1, Math.max(0, Math.floor((elapsed - SAMPLE_MS.queue) / SAMPLE_MS.stage)))
    return { status: 'running', stage: STAGES[index], queue_position: null }
  }
  return { status: 'queued', stage: null, queue_position: elapsed < SAMPLE_MS.queue / 2 ? 1 : 0 }
}

const editingPlan = (ad) => Object.values(ad.plans).find((plan) => plan.status === 'queued' || plan.status === 'running')

// ---- 광고 만들기 ----

// fields: 서버로 보내는 값과 같은 snake_case. 돌려주는 값: { ok: true, adId }
export async function createAd({ photo, fields }) {
  const id = `sample-${Date.now().toString(36)}`
  let shrunk
  try {
    shrunk = await shrinkPhoto(photo)
  } catch {
    return no(422, '사진을 읽지 못했습니다. 다른 사진으로 올려 주세요.')
  }
  const headline = fields.idea ? fields.idea.slice(0, 18) : `오늘의 ${fields.product_name}`
  const footer = [fields.product_name, fields.unit, priceText(fields.price_krw)].filter(Boolean).join(' · ')
  ads[id] = {
    id,
    createdAt: Date.now(),
    status: 'awaiting',
    draft: { phase: 'slogan', revision: 1, slogans: [headline], headline, proofs: [], style: '' },
    fields: { product_name: fields.product_name, unit: fields.unit, price_krw: Number(fields.price_krw), usage_example: fields.usage_example, notes: fields.notes },
    photo: shrunk,
    versions: [{ id: 'original', parent: null, request: '', notes: [], created: null, look: { headline, footer } }],
    current: 'original',
    plans: {},
  }
  save()
  return { ok: true, adId: id }
}

export const proofLook = (n) => n % 3 === 0
  ? { headlineColor: '#b73e14', headlineFont: 'sans-serif' }
  : n % 3 === -1 ? { headlineColor: '#1853ac', headlineFont: 'sans-serif' }
  : { headlineColor: '#16483b', headlineFont: 'serif' }

export async function planProof(id) {
  if (!ads[id]) return no(404, '없는 광고입니다.')
  return ok({ analysis: '예시 모드에서는 실제 분석이나 글자 수정 없이 선택 과정만 확인할 수 있어요.',
    color: '파랑으로 변경', hex: '#1853ac', shape: '둥근 획으로 변경', effect: '입체감 추가',
    size: '첫 단어 확대', recommended: [] })
}

export async function advanceAd(adId, { revision, action, selected, headline, style }) {
  const ad = ads[adId]
  if (!ad || ad.status !== 'awaiting' || revision !== ad.draft.revision) return no(409, '다시 열어 주세요.')
  const draft = ad.draft
  if (action === 'poster') {
    if (!draft.proofs.includes(selected)) return no(422, '글자를 선택해 주세요.')
    Object.assign(ad.versions[0].look, proofLook(selected), { headline: draft.headline })
    ad.status = 'creating'
    ad.createdAt = Date.now()
  } else if (action === 'revise') {
    draft.proofs.push(-3 * (revision + 1))
  } else if (action === 'lettering') {
    if (headline !== draft.headline) draft.proofs = []
    draft.headline = headline
    draft.style = style
    draft.proofs.push(...[0, 1, 2].map(i => -((revision + 1) * 3 + i)))
  } else {
    draft.proofs = []
    draft.headline = `${ad.fields.product_name} 한 번 더`.slice(0, 24)
    draft.slogans = [draft.headline]
  }
  draft.revision++
  draft.phase = action === 'revise' ? 'lettering' : action
  save()
  return ok({ ad_id: adId })
}

export async function getAd(adId) {
  const ad = ads[adId]
  if (!ad) return no(404, '없는 광고입니다.')
  advance(ad)
  const ready = ad.status === 'ready'
  const messages = { failed: '사진에서 제품을 찾지 못했습니다. 제품이 잘 보이는 사진으로 다시 올려 주세요.', cancelled: '광고 만들기를 그만두었습니다.' }
  return ok({
    ad_id: ad.id,
    ...createStatus(ad),
    ...(!ready && ad.draft),
    message: messages[ad.status] ?? '',
    current: ready ? ad.current : null,
    image_url: ready ? await versionImage(ad, ad.current) : null,
    fields: ad.fields,
    created: iso(ad.createdAt),
    editing_plan_id: ready ? editingPlan(ad)?.id ?? null : null,
  })
}

export async function cancelAd(adId) {
  const ad = ads[adId]
  if (!ad) return no(404, '없는 광고입니다.')
  advance(ad)
  if (ad.status === 'awaiting') {
    ad.status = 'cancelled'
    save()
    return ok({ ad_id: adId, status: ad.status })
  }
  if (ad.status !== 'creating') return no(409, '이미 끝난 작업입니다.')
  const { status } = createStatus(ad)
  if (status === 'queued') ad.status = 'cancelled'
  else ad.cancelAt = ad.cancelAt ?? Date.now() + SAMPLE_MS.cancel
  save()
  return ok({ ad_id: adId, status: status === 'queued' ? 'cancelled' : 'running' })
}

export async function listAds() {
  const ready = Object.values(ads).filter((ad) => {
    advance(ad)
    return ad.status === 'ready'
  })
  const items = await Promise.all(ready.map(async (ad) => ({
    ad_id: ad.id,
    product_name: ad.fields.product_name,
    current: ad.current,
    version_count: ad.versions.length,
    image_url: await versionImage(ad, ad.current),
    updated: iso(Math.max(ad.createdAt, ...ad.versions.map((item) => item.created ?? 0))),
  })))
  return ok({ ads: items.sort((a, b) => b.updated.localeCompare(a.updated)) })
}

// ---- 고치기 ----

async function planBody(ad, plan) {
  return {
    plan_id: plan.id,
    status: plan.status,
    request: plan.request,
    base: plan.base,
    steps: plan.keys.map((key) => ({ branch: RULES[key].branch, label: RULES[key].label, layer: RULES[key].layer, summary: RULES[key].summary, arguments: {} })),
    clarify: plan.clarify,
    queue_position: plan.status === 'queued' ? 0 : null,
    version: plan.version ?? null,
    notes: plan.notes ?? [],
    error: plan.error ?? null,
    image_url: plan.status === 'done' ? await versionImage(ad, plan.version) : null,
  }
}

export async function planEdit(adId, request) {
  await wait(SAMPLE_MS.plan)
  const ad = ads[adId]
  if (!ad || ad.status !== 'ready') return no(404, '없는 광고입니다.')
  const text = String(request ?? '').trim()
  if (!text) return no(422, '어떻게 고칠지 적어 주세요.')
  if (text.length > 200) return no(422, '요청은 200자 이하로 적어 주세요.')
  const { keys, clarify } = planSampleEdit(text)
  const plan = { id: `plan-${Date.now().toString(36)}`, status: 'planned', request: text, base: ad.current, keys, clarify }
  ad.plans[plan.id] = plan
  save()
  return ok(await planBody(ad, plan))
}

export async function answerEdit(adId, planId, answers) {
  await wait(SAMPLE_MS.plan)
  const ad = ads[adId]
  const plan = ad?.plans[planId]
  if (!plan) return no(404, '없는 수정 계획입니다.')
  if (!plan.clarify.length) return no(409, '답할 질문이 없습니다.')
  if (!Array.isArray(answers) || answers.length !== plan.clarify.length || answers.some((branch, index) => !plan.clarify[index].choices.some((choice) => choice.branch === branch))) {
    return no(422, '보기에서 골라 주세요.')
  }
  const branches = new Set(plan.keys.map((key) => RULES[key].branch))
  const added = answers.map((branch) => ANSWER_RULE[branch]).filter((key) => key && !branches.has(RULES[key].branch))
  Object.assign(plan, { keys: byLayer([...plan.keys, ...added]), clarify: [] })
  save()
  return ok(await planBody(ad, plan))
}

export async function applyEdit(adId, planId) {
  const ad = ads[adId]
  const plan = ad?.plans[planId]
  if (!plan) return no(404, '없는 수정 계획입니다.')
  advance(ad)
  if (plan.clarify.length) return no(409, '되물은 질문에 먼저 답해 주세요.')
  if (!plan.keys.length) return no(409, '고칠 내용을 찾지 못했습니다. 다시 적어 주세요.')
  if (plan.status !== 'planned') return no(409, '이미 실행한 수정 계획입니다.')
  if (editingPlan(ad)) return no(409, '광고를 고치는 중이라 끝난 뒤에 다시 고칠 수 있습니다.')
  if (plan.base !== ad.current) return no(409, '그사이 광고가 바뀌었습니다. 다시 요청해 주세요.')
  const fast = plan.keys.every((key) => RULES[key].layer === 'text' || RULES[key].branch === 'image_tone')
  Object.assign(plan, { status: 'queued', startedAt: Date.now(), takes: fast ? SAMPLE_MS.fast : SAMPLE_MS.slow })
  save()
  return ok({ plan_id: planId })
}

export async function getEdit(adId, planId) {
  const ad = ads[adId]
  const plan = ad?.plans[planId]
  if (!plan) return no(404, '없는 수정 계획입니다.')
  advance(ad)
  return ok(await planBody(ad, plan))
}

// ---- 버전 ----

async function versionsBody(ad) {
  const versions = await Promise.all(ad.versions.map(async (item) => ({
    id: item.id,
    parent: item.parent,
    request: item.request,
    notes: item.notes,
    created: item.created ? iso(item.created) : null,
    image_url: await versionImage(ad, item.id),
  })))
  return { current: ad.current, versions }
}

export async function getVersions(adId) {
  const ad = ads[adId]
  if (!ad || ad.status !== 'ready') return no(404, '없는 광고입니다.')
  advance(ad)
  return ok(await versionsBody(ad))
}

export async function revert(adId, version) {
  const ad = ads[adId]
  if (!ad || ad.status !== 'ready') return no(404, '없는 광고입니다.')
  advance(ad)
  if (editingPlan(ad)) return no(409, '광고를 고치는 중이라 끝난 뒤에 되돌릴 수 있습니다.')
  if (!ad.versions.some((item) => item.id === version)) return no(422, '없는 버전입니다.')
  ad.current = version
  save()
  return ok(await versionsBody(ad))
}
