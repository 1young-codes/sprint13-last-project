import { test } from 'node:test'
import assert from 'node:assert/strict'
import { ANGLE_LABELS, ANGLE_PRESETS, estimateMinutes } from './anglePresets.js'

test('각도와 활용 예시를 한 장씩 확대하는 시간을 포함한다', () => {
  assert.equal(estimateMinutes(0), 7)
  assert.equal(estimateMinutes(1), 10)
  assert.equal(estimateMinutes(2), 13)
  assert.equal(estimateMinutes(0, { usageCount: 3 }), 13)
  assert.equal(estimateMinutes(0, { usageCount: 0 }), estimateMinutes(0))
  assert.equal(estimateMinutes(0, { usagePhoto: false, usageCount: 3 }), 1)
  assert.equal(estimateMinutes(1, { usagePhoto: false }), 3)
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

test('사진 다시 만들기에는 확대 시간을 포함하고 문구에는 포함하지 않는다', async () => {
  const { redoSeconds, formatDuration } = await import('./anglePresets.js')
  assert.equal(formatDuration(redoSeconds({ kind: 'photo', post: 'product_photo', angle: 'low_angle' })), '약 3분')
  assert.equal(formatDuration(redoSeconds({ kind: 'photo', post: 'usage_example' })), '약 6분')
  assert.equal(formatDuration(redoSeconds({ kind: 'caption', post: 'product_photo' })), '약 15초')
  assert.equal(formatDuration(redoSeconds({ kind: 'revise' })), '약 15초')
})
