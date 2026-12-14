import { test } from 'node:test'
import assert from 'node:assert/strict'
import { ANGLE_LABELS, ANGLE_PRESETS, estimateMinutes } from './anglePresets.js'

test('예상 시간: 활용 예시 3개면 약 8분 (12/7 실측 456초), 하나 늘 때마다 늘어난다', () => {
  assert.ok(Math.abs(estimateMinutes(0, { usageCount: 3 }) * 60 - 456) < 60)
  assert.ok(estimateMinutes(0, { usageCount: 2 }) > estimateMinutes(0, { usageCount: 1 }))
  assert.equal(estimateMinutes(0, { usageCount: 0 }), estimateMinutes(0)) // 빈 칸이어도 한 장 기준
  assert.equal(estimateMinutes(0, { usagePhoto: false, usageCount: 3 }), 1) // 사진을 안 만들면 개수와 상관없다
})

test('예상 시간: 각도 없으면 약 5분 (11/30 활용 예시 사진 포함 304.7초)', () => {
  assert.equal(estimateMinutes(0), 5)
  assert.ok(Math.abs(estimateMinutes(0) * 60 - 304.7) < 60)
})

test('예상 시간: 각도 한 장에 약 85초씩 더해진다 (실측 1개 400.7초, 계산 2개 약 8분)', () => {
  assert.equal(estimateMinutes(1), 7)
  assert.equal(estimateMinutes(2), 8)
  assert.ok(Math.abs(estimateMinutes(1) * 60 - 400.7) < 60)
})

test('예상 시간: 각도를 더 고르면 줄지 않는다', () => {
  assert.ok(estimateMinutes(0) >= 1)
  for (let count = 1; count <= ANGLE_PRESETS.length; count += 1) {
    assert.ok(estimateMinutes(count) >= estimateMinutes(count - 1), `${count}개`)
  }
})

test('각도 이름: 서버 각도 id마다 한국어 이름이 있다', () => {
  for (const preset of ANGLE_PRESETS) {
    assert.match(ANGLE_LABELS[preset.id], /[가-힣]/)
  }
})

test('예상 시간: 활용 예시 사진을 안 만들면(usage_photo false) 약 5분이 빠진다', () => {
  assert.equal(estimateMinutes(0, { usagePhoto: false }), 1)
  assert.equal(estimateMinutes(1, { usagePhoto: false }), 2)
  assert.ok(estimateMinutes(0) - estimateMinutes(0, { usagePhoto: false }) >= 4)
})

test('다시 만들기 시간: 대표 사진과 문구는 짧고, 각도는 약 85초, 활용 예시 사진은 약 5분', async () => {
  const { redoSeconds, formatDuration } = await import('./anglePresets.js')
  assert.equal(formatDuration(redoSeconds({ kind: 'photo', post: 'product_photo', angle: 'low_angle' })), '약 1분 30초')
  assert.equal(formatDuration(redoSeconds({ kind: 'photo', post: 'usage_example' })), '약 5분')
  assert.equal(formatDuration(redoSeconds({ kind: 'caption', post: 'product_photo' })), '약 15초')
  assert.equal(formatDuration(redoSeconds({ kind: 'revise' })), '약 15초')
})
