// 게시글 만들기 입력값 검사. 화면 모양과 서버 연결이 들어 있지 않아 테스트에서 바로 부를 수 있다.

// 문구 생성 함수(유진님, generate_product_captions)가 받는 값과 같은 칸
export const EMPTY_FORM = { productName: '', unit: '', price: '', usageExample: '', notes: '' }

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
    !form.usageExample.trim() && '활용 예시',
  ].filter(Boolean)
}

// 활용 예시 칸에 적힌 항목들 (쉼표로 나눈다). 겹치면 한 번만 둔다(서버 usage_items와 같다)
export function usageItems(text) {
  return [...new Set(text.split(/[,，、]/).map((item) => item.trim()).filter(Boolean))]
}

// 추천 후보를 눌렀을 때: 이미 있으면 빼고, 없으면 쉼표로 이어 붙인다.
export function toggleUsage(text, suggestion) {
  const items = usageItems(text)
  const next = items.includes(suggestion) ? items.filter((item) => item !== suggestion) : [...items, suggestion]
  return next.join(', ')
}

// 추천 후보 정리: 후보 안의 쉼표는 가운뎃점으로 바꾼다.
// 칸은 쉼표로 항목을 나누기 때문에, "회, 초밥" 같은 후보는 눌러도 선택으로 보이지 않고 두 번 들어가게 된다 (#35 상훈님 의견).
export function cleanSuggestions(list) {
  const cleaned = list.map((item) => item.replace(/\s*[,，、]\s*/g, '·').trim()).filter(Boolean)
  return [...new Set(cleaned)]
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
    if (!name || seen.has(name)) continue
    seen.add(name)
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
