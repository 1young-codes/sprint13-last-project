import { test } from 'node:test'
import assert from 'node:assert/strict'
import { postSlides, usageSlides } from './postSlides.js'

test('제품 소개 사진: 첫 장은 원본, 그 뒤는 서버가 준 순서대로 각도 사진', () => {
  const slides = postSlides({
    image_url: '/original.jpg',
    angle_images: [
      { angle: 'low_angle', image_url: '/low.jpg', error: null },
      { angle: 'tilt_up', image_url: '/tilt.jpg', error: null },
    ],
  })
  assert.deepEqual(slides.map((slide) => slide.key), ['original', 'low_angle', 'tilt_up'])
  assert.deepEqual(slides.map((slide) => slide.url), ['/original.jpg', '/low.jpg', '/tilt.jpg'])
  assert.deepEqual(slides.map((slide) => slide.label), ['원본', '올려다보기', '위로 기울이기'])
})

test('제품 소개 사진: 각도 사진이 없으면 원본 한 장뿐이다', () => {
  assert.deepEqual(postSlides({ image_url: '/original.jpg' }), [{ key: 'original', label: '원본', url: '/original.jpg' }])
  assert.equal(postSlides({ image_url: '/original.jpg', angle_images: [] }).length, 1)
})

test('제품 소개 사진: 실패한 각도는 이유를 함께 담고, 모르는 각도는 id를 이름으로 쓴다', () => {
  const slides = postSlides({
    image_url: '/original.jpg',
    angle_images: [
      { angle: 'low_angle', image_url: null, error: '이 각도는 만들지 못했습니다.' },
      { angle: 'new_angle', image_url: '/new.jpg', error: null },
    ],
  })
  assert.equal(slides[1].error, '이 각도는 만들지 못했습니다.')
  assert.equal(slides[1].url, null)
  assert.equal(slides[2].label, 'new_angle')
})

test('제품 소개 사진: 아직 만드는 중인 각도는 끝난 사진 뒤에 "만드는 중"으로 붙는다', () => {
  const slides = postSlides({ image_url: '/original.jpg', angle_images: [{ angle: 'low_angle', image_url: '/low.jpg' }] }, ['tilt_up', 'high_angle'])
  assert.deepEqual(slides.map((slide) => slide.key), ['original', 'low_angle', 'tilt_up', 'high_angle'])
  assert.deepEqual(slides.map((slide) => Boolean(slide.pending)), [false, false, true, true])
  assert.equal(slides[2].label, '위로 기울이기')
  assert.equal(slides[2].url, undefined)
})

test('활용 예시 사진: 고른 활용 예시마다 한 장이고, 이름은 활용 예시 그대로다', () => {
  const slides = usageSlides({
    image_url: '/usage-1.jpg',
    usage_images: [
      { usage: '구이', image_url: '/usage-1.jpg', error: null },
      { usage: '찜', image_url: null, error: '활용 예시 사진을 만들지 못했습니다.' },
    ],
  })
  assert.deepEqual(slides, [
    { key: '구이', label: '구이', url: '/usage-1.jpg', error: null },
    { key: '찜', label: '찜', url: null, error: '활용 예시 사진을 만들지 못했습니다.' },
  ])
})

test('활용 예시 사진: 예전 서버(usage_images 없음)는 한 장', () => {
  assert.deepEqual(usageSlides({ image_url: '/usage.jpg' }), [{ key: 'usage', label: '활용 예시', url: '/usage.jpg' }])
})
