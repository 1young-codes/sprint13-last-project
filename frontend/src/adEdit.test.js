import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createEstimate, designLabel, checkAdForm, createProgressText, editProgressText, readPlan, versionName } from './adEdit.js'

// 계약 문서(#80) 3-2의 수정 계획 예시
const step = (branch, layer, summary) => ({ branch, label: branch, layer, summary, arguments: {} })
test('생성 예상 시간은 시안 수와 경과 시간에 따라 바뀐다', () => {
  assert.match(createEstimate(1), /5~7분/)
  assert.match(createEstimate(2), /8~12분/)
  assert.match(createEstimate(2, 540), /3분 이내/)
  assert.notEqual(createEstimate(1), createEstimate(2))
  assert.notEqual(createEstimate(2, 60), createEstimate(2, 180))
  assert.match(createEstimate(2, 9000), /오래/)
  assert.match(createProgressText({ stage: 'mobile' }), /휴대폰/)
  assert.match(createProgressText({ stage: 'review', progress: { step: 'poster_commercial' } }), /실제 광고/)
  assert.match(createProgressText({ stage: 'typeset', progress: { step: 'poster_material' } }), /질감/)
})

test('미통과 시안 번호를 건너뛰어도 수정 횟수는 따로 센다', () => {
  const options = [{ id: 'original', candidate: 1 }, { id: 'v1', candidate: 3 }, { id: 'v2' }]
  assert.deepEqual(options.map((item) => designLabel(item, options)), ['시안 1', '시안 3', '1번째 수정'])
})

const planned = {
  plan_id: '3f9a1c2b7d10',
  status: 'planned',
  steps: [step('image_background', 'image', '배경을 바닷가로 바꿉니다'), step('text_size', 'text', '제목을 1.3배로 키웁니다')],
  clarify: [],
}

test('수정 계획에서 화면에 보일 값만 꺼내고, 사진 수정이 있으면 느린 수정으로 본다', () => {
  const plan = readPlan(planned)
  assert.equal(plan.planId, '3f9a1c2b7d10')
  assert.deepEqual(plan.steps.map((item) => item.summary), ['배경을 바닷가로 바꿉니다', '제목을 1.3배로 키웁니다'])
  assert.equal(plan.fast, false)
  assert.equal(plan.empty, false)
})

test('글자와 색감·밝기(image_tone)만 고치면 빠른 수정', () => {
  assert.equal(readPlan({ ...planned, steps: [step('text_size', 'text', 'a'), step('image_tone', 'image', 'b')] }).fast, true)
})

test('확정한 수정과 되물음이 함께 오면 둘 다 남기고, 둘 다 없으면 빈 계획', () => {
  const clarify = [{ question: '무엇을 바꿀까요?', choices: [{ branch: 'image_tone', label: '색감·밝기' }, { branch: 'text_font', label: '폰트' }] }]
  const mixed = readPlan({ ...planned, steps: [planned.steps[1]], clarify })
  assert.equal(mixed.steps.length, 1)
  assert.deepEqual(mixed.clarify[0].choices.map((choice) => choice.branch), ['image_tone', 'text_font'])
  assert.equal(mixed.empty, false)
  assert.equal(readPlan({ ...planned, steps: [] }).empty, true)
  assert.equal(readPlan(null).empty, true)
})

test('만들기 단계와 대기 순서 문장. 앞에 0개는 숫자를 뺀다', () => {
  assert.equal(createProgressText({ status: 'queued', queue_position: 2 }), '순서를 기다리는 중입니다 (앞에 2개)')
  assert.equal(createProgressText({ status: 'queued', queue_position: 0 }), '순서를 기다리는 중입니다')
  assert.equal(createProgressText({ status: 'running', stage: null }), '광고를 준비하는 중입니다')
  assert.equal(createProgressText({ status: 'running', stage: 'scene' }), '상품에 맞는 배경 사진을 만드는 중입니다')
  assert.equal(editProgressText({ status: 'running' }), '광고를 고치는 중입니다')
})

test('버전 이름', () => {
  assert.equal(versionName('original'), '처음 광고')
  assert.equal(versionName('v2'), '2번째 수정')
})

test('광고 만들기 입력: 사진·품목·가격이 필수, 가격은 0보다 큰 숫자', () => {
  const form = { productName: '도미', unit: '', price: '25000', usageExample: '', notes: '', idea: '' }
  assert.equal(checkAdForm(form, true).canStart, true)
  assert.deepEqual(checkAdForm({ ...form, productName: ' ', price: '' }, false).missing, ['제품 사진', '품목', '가격'])
  assert.equal(checkAdForm({ ...form, price: '0' }, true).priceError, true)
  assert.equal(checkAdForm({ ...form, price: '2만원' }, true).canStart, false)
  assert.deepEqual(checkAdForm({ ...form, idea: 'a'.repeat(201) }, true).tooLong, ['분위기'])
})

test('생성형 제목은 빠른 글꼴 교체와 소요 시간 안내가 다르다', () => {
  assert.equal(readPlan({ steps: [step('text_lettering', 'text', '레터링')] }).fast, false)
  assert.equal(readPlan({ steps: [step('text_font', 'text', '글꼴')] }).fast, true)
})
