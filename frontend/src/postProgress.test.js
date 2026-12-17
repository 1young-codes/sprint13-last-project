import { test } from 'node:test'
import assert from 'node:assert/strict'
import { postProgress } from './postProgress.js'
import { usageSlides } from './postSlides.js'

const PRODUCT = {
  image_url: '/jobs/1/files/product_photo.png',
  angle_images: [
    { angle: 'low_angle', image_url: '/jobs/1/files/low_angle.png', error: null },
    { angle: 'wide_angle', image_url: null, error: '이 각도는 만들지 못했습니다.' },
  ],
}

test('대기 중: 앞에 몇 개가 있는지 알려 준다', () => {
  const result = postProgress({ status: 'queued', queue_position: 2, angles: [] })
  assert.equal(result.waiting, true)
  assert.equal(result.statusText, '순서를 기다리는 중입니다 (앞에 2개)')
  assert.equal(postProgress({ status: 'queued', queue_position: 0 }).statusText, '순서를 기다리는 중입니다')
})

test('만드는 중: 아직 안 끝난 각도와 진행 숫자를 계산한다', () => {
  const job = { status: 'running', angles: ['low_angle', 'wide_angle', 'high_angle'], product_photo: { ...PRODUCT, angle_images: PRODUCT.angle_images.slice(0, 1) } }
  const result = postProgress(job)
  assert.deepEqual(result.pendingAngles, ['wide_angle', 'high_angle'])
  assert.equal(result.finished, 1)
  assert.match(result.statusText, /^각도 사진을 만드는 중입니다 \(1\s\/\s3\)$/)
})

test('각도가 다 끝나면 활용 예시 사진과 문구를 만드는 중이라고 알려 준다', () => {
  const job = { status: 'running', angles: ['low_angle', 'wide_angle'], product_photo: PRODUCT }
  assert.equal(postProgress(job).statusText, '활용 예시 사진과 문구를 만드는 중입니다')
})

test('완료: 실패한 각도와 체크를 끈 사진은 게시할 사진에서 빠진다', () => {
  const job = { status: 'ready', angles: ['low_angle', 'wide_angle'], product_photo: PRODUCT, usage_example: {} }
  const all = postProgress(job)
  assert.equal(all.ready, true)
  assert.equal(all.waiting, false)
  assert.deepEqual(all.chosen.map((slide) => slide.key), ['original', 'low_angle'])

  assert.deepEqual(all.publishAngles, ['low_angle']) // 실패한 각도는 보내지 않는다
  assert.equal(postProgress(job, ['low_angle']).publishAngles.length, 0) // 체크를 끄면 대표 사진 한 장만

  const withoutOriginal = postProgress(job, ['original'])
  assert.deepEqual(withoutOriginal.chosen.map((slide) => slide.key), ['low_angle'])
})

test('사진이 10장을 넘으면 게시할 수 없다고 알린다', () => {
  const angles = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'a8', 'a9', 'a10']
  const product = { image_url: '/o.png', angle_images: angles.map((angle) => ({ angle, image_url: `/${angle}.png`, error: null })) }
  const job = { status: 'ready', angles, product_photo: product, usage_example: {} }
  assert.equal(postProgress(job).tooMany, true) // 대표 1장 + 각도 10장 = 11장
  assert.equal(postProgress(job, ['a10']).tooMany, false)
})

test('대표 사진이 아직 없으면 게시할 사진도 없다', () => {
  const result = postProgress({ status: 'running', angles: ['low_angle'] })
  assert.deepEqual(result.chosen, [])
  assert.equal(result.statusText, '사진과 문구를 만드는 중입니다')
})

test('서버가 단계(stage)를 알려 주면 그 단계로 안내한다', () => {
  const base = { status: 'running', angles: ['low_angle', 'wide_angle'], product_photo: { ...PRODUCT, angle_images: PRODUCT.angle_images.slice(0, 1) } }
  assert.equal(postProgress({ ...base, stage: 'retouch', product_photo: null }).statusText, '대표 사진을 보정하는 중입니다')
  assert.match(postProgress({ ...base, stage: 'angles' }).statusText, /^각도 사진을 만드는 중입니다 \(1\s\/\s2\)$/)
  assert.equal(postProgress({ ...base, stage: 'usage_photo' }).statusText, '활용 예시 사진을 만드는 중입니다 (약 6분)')
  assert.equal(postProgress({ ...base, stage: 'texts' }).statusText, '문구와 해시태그를 만드는 중입니다')
  assert.equal(postProgress({ ...base, stage: 'usage_photo', usageCount: 3 }).statusText, '활용 예시 사진 3장을 만드는 중입니다 (약 12분)')
})

test('활용 예시 사진을 안 만드는 작업이면 각도 뒤에 문구만 만든다고 안내한다', () => {
  const job = { status: 'running', usage_photo: false, angles: ['low_angle'], product_photo: { ...PRODUCT, angle_images: PRODUCT.angle_images.slice(0, 1) } }
  assert.equal(postProgress(job).statusText, '문구와 해시태그를 만드는 중입니다')
})

test('활용 예시: 고른 활용 예시마다 사진 한 장, 예전 서버는 한 장', () => {
  const usage = {
    image_url: '/u0.png',
    usage_images: [
      { usage: '회', image_url: '/u0.png', error: null },
      { usage: '구이', image_url: null, error: '활용 예시 사진을 만들지 못했습니다.' },
    ],
  }
  assert.deepEqual(usageSlides(usage).map((slide) => [slide.key, slide.url]), [['회', '/u0.png'], ['구이', null]])
  assert.deepEqual(usageSlides({ image_url: '/old.png' }), [{ key: 'usage', label: '활용 예시', url: '/old.png' }])
})
