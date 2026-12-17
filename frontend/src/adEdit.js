// 광고 만들기와 광고 고치기(후수정, #74)에서 서버 응답을 화면에 보여 줄 값으로 바꾼다. 화면 모양과 서버 연결은 들어 있지 않다.
// 주소와 값은 docs/ad-post-edit-integration-contract.md(#80) 3-2장을 따른다.

// 서버가 받는 글자 수 (계약 3-2 POST /ads, POST /ads/{ad_id}/edit)
export const LIMITS = { productName: 50, unit: 30, usageExample: 200, notes: 200, idea: 200 }
export const MAX_REQUEST = 200

// 사장님께 보여 줄 안내 문장 (계약 3-2)
export const NOTHING_TO_EDIT = '고칠 내용을 찾지 못했습니다. 다시 적어 주세요.'
export const CREATE_FAILED = '광고를 만들지 못했습니다. 다시 시도해 주세요.'
export const EDIT_FAILED = '광고를 고치지 못했습니다. 이전 광고는 그대로입니다.'
export const SERVER_RESTARTED = '서버가 다시 켜져 작업을 찾을 수 없습니다. 다시 시도해 주세요.'
export const PLAN_LOST = '수정 요청을 다시 입력해 주세요.'

// 예상 시간 (계약 2장. VM에서 재 보고 바꾼다)
// 기획·모델 준비·레터링 시간과 시안별 생성 시간을 분리한다. 대기열은 포함하지 않는다.
export function createEstimate(total = 1, elapsed = 0) {
  // 1단계 고속 파이프라인(steps=20, 단일 레터링 재사용, 경량 검수) 기준 추정치다.
  const low = Math.ceil((120 + total * 180 - elapsed) / 60)
  const high = Math.ceil((120 + total * 300 - elapsed) / 60)
  if (high <= 0) return '예상보다 오래 걸리고 있어요'
  if (low <= 0) return `약 ${high}분 이내로 예상해요`
  const range = `${low}~${high}분`
  return elapsed ? `약 ${range} 남음` : `예상 ${range} · 대기 시간 제외`
}

export function designLabel(item, versions) {
  if (item.candidate) return `시안 ${item.candidate}`
  if (!versions.some((v) => v.candidate)) return versionName(item.id)
  const edits = versions.filter((v) => !v.candidate)
  return `${edits.findIndex((v) => v.id === item.id) + 1}번째 수정`
}
export const FAST_ESTIMATE = '30초쯤 걸려요.'
export const SLOW_ESTIMATE = '이미지를 새로 그리고 검수해 몇 분 걸릴 수 있어요.'

// 만드는 중 단계별 문장 (계약 3-2 GET /ads/{ad_id})
const STAGE_TEXT = {
  brief: '광고 문구와 구도를 기획하는 중입니다',
  scene: '상품에 맞는 배경 사진을 만드는 중입니다',
  typeset: '잘 읽히는 자리에 글자를 배치하는 중입니다',
  review: '상품과 글자, 배치를 검수하고 있어요',
  mobile: '휴대폰 크기에서도 잘 읽히는지 확인하고 있어요',
  compose: '광고를 마무리하는 중입니다',
}

// 순서를 기다릴 때: 앞에 0개는 숫자를 빼고 말한다 (워커가 막 꺼내기 직전 0이 온다)
function queueText(position) {
  return position > 0 ? `순서를 기다리는 중입니다 (앞에 ${position}개)` : '순서를 기다리는 중입니다'
}

// 광고 만들기 상태 → 안내 문장
export function createProgressText(ad) {
  if (ad?.status === 'queued') return queueText(ad.queue_position)
  const detail = {
    poster_material: '상품에 맞는 질감으로 제목을 새로 그리고 있어요',
    poster_commercial: '완성본을 실제 광고와 비교해 검수하고 있어요',
    poster_recompose: '검수 결과에 맞춰 배경과 글자 배치를 다시 디자인하고 있어요',
    poster_blind_review: '실제 광고와 나란히 놓고 한 번 더 비교하고 있어요',
    poster_price_colour: '가격이 또렷하게 보이도록 색을 조정하고 있어요',
    poster_support_options: '상품명과 가격을 읽기 좋은 자리에 배치하고 있어요',
  }
  return detail[ad?.progress?.step] ?? STAGE_TEXT[ad?.stage] ?? '광고를 준비하는 중입니다'
}

// 광고 고치기 상태 → 안내 문장 (고치기 응답에는 stage가 없다)
export function editProgressText(edit) {
  if (edit?.status === 'queued') return queueText(edit.queue_position)
  return '광고를 고치는 중입니다'
}

export const isCreating = (status) => status === 'queued' || status === 'running'
export const isEditing = (status) => status === 'queued' || status === 'running'

// 빠른 수정: 글자만, 또는 색감·밝기(image_tone)만. 색감·밝기는 사진 수정이지만 그래픽 메모리 없이 몇 초면 끝난다 (계약 3-2)
export function isFastPlan(steps) {
  return steps.every((step) => (step.layer === 'text' && step.branch !== 'text_lettering') || step.branch === 'image_tone')
}

// POST /ads/{ad_id}/edit 또는 .../answer 응답(수정 계획)을 화면 값으로 바꾼다.
//   steps: [{ branch, label, summary, layer }] 확정된 수정
//   clarify: [{ question, choices: [{ branch, label }] }] 되물음. steps와 함께 올 수 있다
//   empty: 고칠 것도 물을 것도 없다 → 다시 적게 한다
//   fast: 빠른 수정인지 (예상 시간 안내)
export function readPlan(body) {
  const steps = (Array.isArray(body?.steps) ? body.steps : [])
    .filter((step) => step && typeof step.summary === 'string')
    .map((step) => ({ branch: step.branch ?? '', label: step.label ?? '', summary: step.summary, layer: step.layer === 'image' ? 'image' : 'text' }))
  const clarify = (Array.isArray(body?.clarify) ? body.clarify : [])
    .filter((item) => item && Array.isArray(item.choices) && item.choices.length > 0)
    .map((item) => ({ question: item.question ?? '어떤 것을 고칠까요?', choices: item.choices.map((choice) => ({ branch: choice.branch, label: choice.label ?? choice.branch })) }))
  return {
    planId: typeof body?.plan_id === 'string' ? body.plan_id : null,
    steps,
    clarify,
    empty: steps.length === 0 && clarify.length === 0,
    fast: isFastPlan(steps),
  }
}

// 버전 이름 → 화면 이름
export function versionName(id) {
  if (id === 'original') return '처음 광고'
  const number = /^v(\d+)$/.exec(id ?? '')
  return number ? `${number[1]}번째 수정` : id
}

// 광고 만들기 입력 검사. form: { productName, unit, price, usageExample, notes, idea }, hasPhoto: 사진을 골랐는지
// 돌려주는 값: { missing: [빠진 칸 이름], priceError, tooLong: [너무 긴 칸 이름], canStart }
export function checkAdForm(form, hasPhoto) {
  const missing = []
  if (!hasPhoto) missing.push('제품 사진')
  if (!form.productName.trim()) missing.push('품목')
  if (!form.price.trim()) missing.push('가격')
  const priceError = form.price.trim() !== '' && !(/^\d+$/.test(form.price.trim()) && Number(form.price) > 0)
  const names = { productName: '품목', unit: '단위', usageExample: '활용 예시', notes: '기타', idea: '분위기' }
  const tooLong = Object.keys(LIMITS).filter((key) => form[key].trim().length > LIMITS[key]).map((key) => names[key])
  return { missing, priceError, tooLong, canStart: missing.length === 0 && !priceError && tooLong.length === 0 }
}
