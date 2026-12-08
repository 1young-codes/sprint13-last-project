import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cleanSuggestions, EMPTY_FORM, formatElapsed, missingFields, parsePrice, readSuggestions, toggleUsage, usageItems } from './postForm.js'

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

const FILLED = { productName: '자연산 도미', unit: '1마리', price: '25000', usageExample: '회, 소금구이', notes: '' }

test('빠진 칸: 다 넣으면 비어 있고, 기타는 비어도 된다', () => {
  assert.deepEqual(missingFields({ name: 'domi.jpg' }, FILLED), [])
})

test('빠진 칸: 화면에 보이는 이름으로 순서대로 알려 준다', () => {
  assert.deepEqual(missingFields(null, EMPTY_FORM), ['제품 사진', '품목', '단위', '가격', '활용 예시'])
})

test('빠진 칸: 빈칸만 넣거나 가격이 잘못되면 빠진 것으로 본다', () => {
  const form = { ...FILLED, productName: '   ', price: '0원' }
  assert.deepEqual(missingFields({ name: 'domi.jpg' }, form), ['품목', '가격'])
})

test('활용 예시 항목: 쉼표로 나누고 빈칸을 정리한다', () => {
  assert.deepEqual(usageItems(' 회,  소금구이 ,, 맑은탕 '), ['회', '소금구이', '맑은탕'])
  assert.deepEqual(usageItems(''), [])
  assert.deepEqual(usageItems('회, 구이, 회'), ['회', '구이']) // 서버도 겹친 항목은 한 장만 만든다
})

test('추천 누르기: 없으면 쉼표로 이어 붙이고, 이미 있으면 뺀다', () => {
  assert.equal(toggleUsage('', '회'), '회')
  assert.equal(toggleUsage('회', '소금구이'), '회, 소금구이')
  assert.equal(toggleUsage('회, 소금구이', '회'), '소금구이')
  assert.equal(toggleUsage('직접 쓴 말', '회'), '직접 쓴 말, 회')
})

test('추천 후보: 후보 안의 쉼표는 가운뎃점으로 바꿔서, 눌렀을 때 하나로 들어가고 다시 누르면 빠진다', () => {
  const [item] = cleanSuggestions(['회, 초밥'])
  assert.equal(item, '회·초밥')
  const once = toggleUsage('', item)
  assert.deepEqual(usageItems(once), ['회·초밥'])
  assert.equal(toggleUsage(once, item), '')
})

test('추천 후보: 빈 후보와 겹치는 후보는 뺀다', () => {
  assert.deepEqual(cleanSuggestions(['회', ' ', '회', '구이']), ['회', '구이'])
})

test('추천 응답: 이유(items)가 있으면 이름과 이유를 함께 읽는다', () => {
  const body = {
    suggestions: ['참도미 소금구이', '회, 초밥'],
    items: [
      { name: '참도미 소금구이', reason: ' 술안주로 좋습니다. ' },
      { name: '회, 초밥', reason: '' },
      { name: '참도미 소금구이', reason: '겹친 후보' },
    ],
  }
  assert.deepEqual(readSuggestions(body), [
    { name: '참도미 소금구이', reason: '술안주로 좋습니다.' },
    { name: '회·초밥', reason: '' },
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
