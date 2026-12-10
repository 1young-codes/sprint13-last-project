import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  cleanSuggestions,
  EMPTY_FORM,
  formatElapsed,
  hasUsage,
  missingFields,
  hasStarted,
  parsePrice,
  readSuggestions,
  toggleUsageSelection,
  usageItems,
  usageKey,
  usagePayload,
  usagePhotoItems,
} from './postForm.js'

test('가격: 쉼표, 빈칸, "원"을 붙여 써도 숫자만 읽는다', () => {
  assert.equal(parsePrice('25000'), 25000)
  assert.equal(parsePrice('25,000원'), 25000)
  assert.equal(parsePrice(' 1 2 000 '), 12000)
})

test('가격: 0, 음수, 소수, 글자는 받지 않는다', () => {
  for (const text of ['', '0', '-500', '12.5', '만원', '2만']) {
    assert.equal(parsePrice(text), null, text)
  }
})

const FILLED = { ...EMPTY_FORM, productName: '자연산 도미', unit: '1마리', price: '25000', usageSelections: ['회', '소금구이'] }

test('빠진 칸: 다 넣으면 비어 있고, 기타는 비어도 된다', () => {
  assert.deepEqual(missingFields({ name: 'domi.jpg' }, FILLED), [])
})

test('빠진 칸: 화면에 보이는 이름으로 순서대로 알려 준다', () => {
  assert.deepEqual(missingFields(null, EMPTY_FORM), ['제품 사진', '품목', '단위', '가격', '활용 예시'])
})

test('입력 시작: 아무것도 안 넣거나 빈칸만 넣으면 아직 시작 전이고, 사진이나 칸 하나라도 넣으면 시작이다', () => {
  assert.equal(hasStarted(null, EMPTY_FORM), false)
  assert.equal(hasStarted(null, { ...EMPTY_FORM, productName: '   ', notes: ' ' }), false)
  assert.equal(hasStarted({ name: 'domi.jpg' }, EMPTY_FORM), true)
  assert.equal(hasStarted(null, { ...EMPTY_FORM, price: '2' }), true)
  assert.equal(hasStarted(null, { ...EMPTY_FORM, notes: '무첨가 빼주세요' }), true)
  assert.equal(hasStarted(null, { ...EMPTY_FORM, usageSelections: ['회'] }), true)
})

test('빠진 칸: 빈칸만 넣거나 가격이 잘못되면 빠진 것으로 본다', () => {
  const form = { ...FILLED, productName: '   ', price: '0원' }
  assert.deepEqual(missingFields({ name: 'domi.jpg' }, form), ['품목', '가격'])
})

test('활용 예시 요청: 선택 항목과 메모를 따로 담고 합친 문자열도 보낸다', () => {
  for (const [usageSelections, usageNote, usageExample] of [
    [[], '버터를 바르거나, 에어후라이기에 5분 돌려도 됨', '버터를 바르거나, 에어후라이기에 5분 돌려도 됨'],
    [['도미찜'], '', '도미찜'],
    [['회', '구이'], '', '회, 구이'],
    [[], '현관에 두고 열쇠 담는 용도', '현관에 두고 열쇠 담는 용도'],
    [['버터 토스트'], '에어후라이기에 5분 돌려도 됨', '에어후라이기에 5분 돌려도 됨, 버터 토스트'],
  ]) {
    assert.deepEqual(usagePayload({ usageSelections, usageNote: ` ${usageNote} ` }), {
      usageExample, usageSelections, usageNote,
    })
    assert.deepEqual(missingFields({}, { ...FILLED, usageSelections, usageNote }), [])
  }
})

test('활용 예시 정규화 키·포함 판별: 공백, 유니코드 정규화(NFC/NFD), 영문 대소문자를 무시한다', () => {
  assert.equal(usageKey(' 새우  튀김 '), '새우튀김')
  assert.equal(usageKey('새우튀김'.normalize('NFD')), '새우튀김')
  assert.equal(usageKey('BBQ Grill'), 'bbqgrill')
  assert.equal(usageKey(null), '')
  assert.equal(hasUsage(['새우튀김'], '새우 튀김'), true)
  assert.equal(hasUsage(['새우 튀김'], '새우튀김'.normalize('NFD')), true)
  assert.equal(hasUsage(['BBQ'], 'bbq'), true)
  assert.equal(hasUsage(['새우튀김'], '소금구이'), false)
  assert.equal(hasUsage(['새우튀김'], '   '), false)
})

test('활용 예시 항목: 쉼표로 나누고 빈칸을 정리하며 공백·표기만 다른 중복은 첫 표기만 남긴다', () => {
  assert.deepEqual(usageItems(' 회,  소금구이 ,, 맑은탕 '), ['회', '소금구이', '맑은탕'])
  assert.deepEqual(usageItems(''), [])
  assert.deepEqual(usageItems('회, 구이, 회'), ['회', '구이']) // 서버도 겹친 항목은 한 장만 만든다
  assert.deepEqual(usageItems('새우 튀김, 새우튀김'), ['새우 튀김'])
  assert.deepEqual(usageItems('새우튀김, 새우 튀김'), ['새우튀김'])
  assert.deepEqual(usageItems('새우  튀김, 새우튀김'), ['새우 튀김'])
  assert.deepEqual(usageItems(`새우 튀김, ${'새우튀김'.normalize('NFD')}`), ['새우 튀김'])
  assert.deepEqual(usageItems('BBQ, bbq, Bbq'), ['BBQ'])
})

test('활용 예시 사진: 쉼표가 있는 메모는 한 장이고 추천은 고른 순서대로 이어지며 공백·표기 중복은 첫 표기만 남긴다', () => {
  const note = '버터를 바르거나, 에어프라이어에 5분 돌려도 됨'
  assert.deepEqual(usagePhotoItems({ usageNote: ` ${note} `, usageSelections: [] }), [note])
  assert.deepEqual(usagePhotoItems({ usageNote: ' ', usageSelections: [' 회 ', '구이', '회'] }), ['회', '구이'])
  assert.deepEqual(usagePhotoItems({ usageNote: note, usageSelections: ['회·초밥', '버터 토스트', note] }), [
    note, '회·초밥', '버터 토스트',
  ])
  assert.deepEqual(usagePhotoItems({ usageNote: '새우튀김', usageSelections: ['새우 튀김'] }), ['새우튀김'])
  assert.deepEqual(usagePhotoItems({ usageNote: '새우  튀김', usageSelections: ['새우튀김', 'BBQ', 'bbq'] }), ['새우 튀김', 'BBQ'])
  assert.deepEqual(usagePhotoItems({ usageNote: '새우 튀김', usageSelections: ['새우튀김'.normalize('NFD')] }), ['새우 튀김'])
})

test('활용 예시 사진: 10장 경계에서 중복은 한 번만 세고 11장도 자르지 않는다', () => {
  const usageNote = '버터를 바르거나, 에어프라이어에 5분 돌려도 됨'
  const selections = Array.from({ length: 9 }, (_, index) => `추천 ${index + 1}`)

  assert.equal(usagePhotoItems({ usageNote, usageSelections: [...selections, selections[0]] }).length, 10)
  assert.equal(usagePhotoItems({ usageNote: '새우 튀김', usageSelections: [...selections, '새우튀김', '추천1'] }).length, 10)
  assert.equal(usagePhotoItems({ usageNote, usageSelections: [...selections, '추천 10'] }).length, 11)
})

test('추천 누르기: 선택 목록에 없으면 추가하고 공백·표기만 달라도 이미 있으면 뺀다', () => {
  assert.deepEqual(toggleUsageSelection([], '회'), ['회'])
  assert.deepEqual(toggleUsageSelection(['회'], '소금구이'), ['회', '소금구이'])
  assert.deepEqual(toggleUsageSelection(['회', '소금구이'], '회'), ['소금구이'])
  assert.deepEqual(toggleUsageSelection(['새우튀김'], '새우 튀김'), [])
  assert.deepEqual(toggleUsageSelection(['새우튀김', '소금구이'], '새우 튀김'), ['소금구이'])
  assert.deepEqual(toggleUsageSelection(['BBQ', '구이'], 'bbq'), ['구이'])
  assert.deepEqual(toggleUsageSelection(['회'], '   '), ['회'])
})

test('추천 후보: 후보 안의 쉼표는 가운뎃점으로 바꿔서, 눌렀을 때 하나로 들어가고 다시 누르면 빠진다', () => {
  const [item] = cleanSuggestions(['회, 초밥'])
  assert.equal(item, '회·초밥')
  const once = toggleUsageSelection([], item)
  assert.deepEqual(once, ['회·초밥'])
  assert.deepEqual(toggleUsageSelection(once, item), [])
})

test('추천 후보: 빈 후보와 공백·표기만 다른 겹치는 후보는 첫 표기만 남긴다', () => {
  assert.deepEqual(cleanSuggestions(['회', ' ', '회', '구이']), ['회', '구이'])
  assert.deepEqual(cleanSuggestions(['새우 튀김', '새우튀김']), ['새우 튀김'])
  assert.deepEqual(cleanSuggestions(['새우  튀김', '새우튀김']), ['새우 튀김'])
  assert.deepEqual(cleanSuggestions(['BBQ', 'bbq']), ['BBQ'])
})

test('추천 응답: 이유(items)가 있으면 이름과 이유를 함께 읽고 공백 차이 중복도 뺀다', () => {
  const body = {
    suggestions: ['참도미 소금구이', '회, 초밥'],
    items: [
      { name: '참도미 소금구이', reason: ' 술안주로 좋습니다. ' },
      { name: '회, 초밥', reason: '' },
      { name: '참도미 소금구이', reason: '겹친 후보' },
      { name: '참도미소금구이', reason: '공백만 다른 중복 후보' },
      { name: '새우 튀김', reason: '바삭하게 튀겨 먹기 좋습니다.' },
      { name: '새우튀김', reason: '공백 없는 중복 후보' },
    ],
  }
  assert.deepEqual(readSuggestions(body), [
    { name: '참도미 소금구이', reason: '술안주로 좋습니다.' },
    { name: '회·초밥', reason: '' },
    { name: '새우 튀김', reason: '바삭하게 튀겨 먹기 좋습니다.' },
  ])
})

test('추천 응답: 이유가 없는 예전 서버나 이상한 값도 받는다', () => {
  assert.deepEqual(readSuggestions({ suggestions: ['회', '구이'] }), [
    { name: '회', reason: '' },
    { name: '구이', reason: '' },
  ])
  assert.deepEqual(readSuggestions({ suggestions: [], items: [] }), [])
  assert.deepEqual(readSuggestions({ items: [{ reason: '이름 없음' }, null, { name: 3 }] }), [])
  assert.deepEqual(readSuggestions(null), [])
})

test('지난 시간: 분과 초로 읽기 쉽게 쓴다', () => {
  assert.equal(formatElapsed(0), '0초')
  assert.equal(formatElapsed(45_900), '45초')
  assert.equal(formatElapsed(133_000), '2분 13초')
  assert.equal(formatElapsed(-5), '0초')
})
