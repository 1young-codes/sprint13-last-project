import { test } from 'node:test'
import assert from 'node:assert/strict'
import { planSampleEdit } from './sampleAdServer.js'

// 예시 모드 광고 고치기 해석: 서버처럼 사진 수정이 먼저, 막연한 말은 되묻기
test('여러 요청을 사진 수정부터 순서대로 해석한다', () => {
  const { rules, clarify } = planSampleEdit('제목 더 크게, 배경은 바다로')
  assert.deepEqual(rules.map((rule) => rule.branch), ['image_background', 'text_size'])
  assert.deepEqual(clarify, [])
})

test('같은 종류는 한 번만 넣는다', () => {
  const { rules } = planSampleEdit('바다 배경으로')
  assert.deepEqual(rules.map((rule) => rule.summary), ['배경을 바닷가로 바꿉니다'])
})

test('막연한 말은 확정한 수정과 함께 되묻고, 아무것도 못 찾으면 빈 계획', () => {
  const mixed = planSampleEdit('제목 크게, 느낌도 좀 바꿔줘')
  assert.deepEqual(mixed.rules.map((rule) => rule.branch), ['text_size'])
  assert.equal(mixed.clarify.length, 1)
  assert.equal(planSampleEdit('좀 더 예쁘게').clarify.length, 1)
  const none = planSampleEdit('안녕하세요')
  assert.equal(none.rules.length, 0)
  assert.equal(none.clarify.length, 0)
})

test('밝기는 빠른 수정(image_tone)으로 해석한다', () => {
  assert.deepEqual(planSampleEdit('사진 좀 밝게').rules.map((rule) => rule.branch), ['image_tone'])
})
