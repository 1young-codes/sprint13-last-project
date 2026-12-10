import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createSampleJob, sendSampleRedo } from './sampleServer.js'

// 예시 모드도 실제 서버(serving/api.py)가 막는 입력과 요청을 같은 문장으로 막는다 (민기님 #70 리뷰)
const photo = new Blob(['x'], { type: 'image/jpeg' })
const input = (usageExample, angles = []) => ({ photo, productName: '도미', unit: '1마리', priceKrw: 25000, usageExample, notes: '', angles })

test('예시 모드: 활용 예시가 쉼표뿐이면 서버와 같은 문장으로 막는다', () => {
  assert.throws(() => createSampleJob(input(',, ,')), { message: '활용 예시를 입력해 주세요.' })
})

test('예시 모드: 활용 예시가 10개를 넘으면 자르지 않고 막는다 (겹친 항목은 한 번으로 센다)', () => {
  const eleven = Array.from({ length: 11 }, (_, i) => `요리${i + 1}`).join(', ')
  assert.throws(() => createSampleJob(input(eleven)), { message: '활용 예시는 10개까지 고를 수 있습니다.' })
  const tenWithRepeat = Array.from({ length: 10 }, (_, i) => `요리${i + 1}`).concat('요리1').join(', ')
  assert.ok(createSampleJob(input(tenWithRepeat)).jobId)
  const tenWithSpacedDup = Array.from({ length: 10 }, (_, i) => `요리 ${i + 1}`).concat('요리1').join(', ')
  assert.ok(createSampleJob(input(tenWithSpacedDup)).jobId)

  // 새 방식(usageNote + usageSelections)에서도 공백만 다른 중복은 한 번으로 센다
  const nineSelections = Array.from({ length: 9 }, (_, i) => `추천 ${i + 1}`)
  const separatedInput = (usageNote, usageSelections) => ({
    ...input(''),
    usageNote,
    usageSelections,
  })
  assert.ok(createSampleJob(separatedInput('새우 튀김', [...nineSelections, '새우튀김', '추천1'])).jobId)
  assert.throws(() => createSampleJob(separatedInput('새우 튀김', [...nineSelections, '추천 10'])), {
    message: '활용 예시는 10개까지 고를 수 있습니다.',
  })
})

test('예시 모드: 고르지 않은 활용 예시나 각도를 다시 만들라고 하면 422로 답한다', () => {
  const { jobId } = createSampleJob(input('회, 구이', ['low_angle']))
  const redo = (post, angle) => sendSampleRedo(jobId, { kind: 'photo', post, angle })
  assert.deepEqual(redo('usage_example', '탕'), { ok: false, status: 422, message: '어느 사진을 다시 만들지 알 수 없습니다.' })
  assert.equal(redo('product_photo', 'fisheye').status, 422)
  assert.equal(redo('product_photo', null).status, 422)
  assert.deepEqual(redo('usage_example', '구이'), { ok: true })
})
