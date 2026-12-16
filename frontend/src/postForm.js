// 게시글 만들기 입력값 검사. 화면 모양과 서버 연결이 들어 있지 않아 테스트에서 바로 부를 수 있다.

// 문구 생성 함수(유진님, generate_product_captions)가 받는 값과 같은 칸
export const EMPTY_FORM = { productName: '', unit: '', price: '', usageSelections: [], usageNote: '', notes: '', tone: '' }

// 가격은 0보다 큰 정수만 받는다. 쉼표나 '원'을 붙여 써도 숫자만 읽는다.
export function parsePrice(text) {
  const digits = text.replace(/[,\s원]/g, '')
  if (!/^\d+$/.test(digits)) return null
  const value = Number(digits)
  return value > 0 ? value : null
}

// 아직 안 넣은 칸 이름 목록. 비어 있으면 시작할 수 있다.
export function missingFields(photo, form) {
  return [
    !photo && '제품 사진',
    !form.productName.trim() && '품목',
    !form.unit.trim() && '단위',
    parsePrice(form.price) === null && '가격',
    !form.usageSelections.length && !form.usageNote.trim() && '활용 예시',
  ].filter(Boolean)
}

// 사장님이 무엇이든 넣기 시작했는지. 아무것도 안 넣었을 때 빠진 칸 안내를 빨갛게 보이면 오류처럼 보여서,
// 사진이나 칸 하나라도 넣은 뒤부터 빨갛게 한다 (12/10 회의)
export function hasStarted(photo, form) {
  return Boolean(photo) || Boolean(form.usageSelections.length) ||
    ['productName', 'unit', 'price', 'usageNote', 'notes'].some((key) => form[key].trim())
}

// 공백·유니코드 정규화(NFC/NFD)·영문 대소문자 차이를 무시한 활용 예시 중복 판별용 키
export function usageKey(text) {
  return String(text ?? '').normalize('NFC').replace(/\s+/g, '').toLowerCase()
}

// 목록 안에 공백·표기만 다른 같은 활용 예시가 이미 있는지 확인한다
export function hasUsage(items, target) {
  const key = usageKey(target)
  return Boolean(key) && items.some((item) => usageKey(item) === key)
}

// 앞뒤·연속 공백을 정리하고, 공백·표기만 다른 중복은 처음 등장한 표기만 남긴다(서버 dedupe_usages와 같다)
function dedupeUsages(list) {
  const seen = new Set()
  const items = []
  for (const item of list) {
    const cleaned = String(item ?? '').trim().replace(/\s+/g, ' ')
    if (!cleaned) continue
    const key = usageKey(cleaned)
    if (!key || seen.has(key)) continue
    seen.add(key)
    items.push(cleaned)
  }
  return items
}

export function toggleUsageSelection(selections, suggestion) {
  const target = String(suggestion ?? '').trim().replace(/\s+/g, ' ')
  const key = usageKey(target)
  if (!key) return selections
  return selections.some((item) => usageKey(item) === key)
    ? selections.filter((item) => usageKey(item) !== key)
    : [...selections, target]
}

// 기존 요청의 합친 문자열은 쉼표로 나누고 중복을 제거한다.
export function usageItems(text) {
  return dedupeUsages(text.split(/[,，、]/))
}

// 새 입력의 사진 목록은 메모 전체가 먼저, 선택 항목이 받은 순서대로 뒤따른다.
export function usagePhotoItems({ usageSelections, usageNote }) {
  return dedupeUsages([usageNote, ...usageSelections])
}

export function usagePayload({ usageSelections, usageNote }) {
  const note = usageNote.trim()
  return {
    usageExample: [note, ...usageSelections].filter(Boolean).join(', '),
    usageSelections,
    usageNote: note,
  }
}

// 기존 서버의 후보 안 쉼표는 가운뎃점으로 표시한다.
export function cleanSuggestions(list) {
  return dedupeUsages(list.map((item) => item.replace(/\s*[,，、]\s*/g, '·')))
}

// 추천 응답을 화면에서 쓰는 모양 [{ name, reason }]으로 바꾼다.
// items(이름과 추천 이유, #44)가 있으면 그것을 쓰고, 없으면 이름만 담은 suggestions를 쓴다(이유는 빈 문자열).
// 이름은 cleanSuggestions와 같이 정리하고, 겹치면 처음 것만 남긴다.
export function readSuggestions(body) {
  const items = Array.isArray(body?.items) ? body.items : []
  const named = items.length
    ? items.filter((item) => typeof item?.name === 'string')
    : (Array.isArray(body?.suggestions) ? body.suggestions : []).filter((item) => typeof item === 'string').map((name) => ({ name }))
  const seen = new Set()
  const list = []
  for (const item of named) {
    const [name] = cleanSuggestions([item.name])
    const key = usageKey(name)
    if (!name || !key || seen.has(key)) continue
    seen.add(key)
    list.push({ name, reason: typeof item.reason === 'string' ? item.reason.trim() : '' })
  }
  return list
}

// 지난 시간을 "2분 13초", "45초"처럼 읽기 쉽게 쓴다 (만드는 동안 보여 줌)
export function formatElapsed(ms) {
  const total = Math.max(0, Math.floor(ms / 1000))
  const minutes = Math.floor(total / 60)
  const seconds = total % 60
  return minutes > 0 ? `${minutes}분 ${seconds}초` : `${seconds}초`
}
