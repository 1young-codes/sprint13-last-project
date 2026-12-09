import { ANGLE_LABELS } from './anglePresets.js'

// 캐러셀에 들어갈 사진 목록. 첫 장은 대표(원본) 사진, 그 뒤는 고른 순서대로 각도 사진.
export function postSlides(result, pendingAngles = []) {
  const slides = [{ key: 'original', label: '원본', url: result.image_url }]
  for (const item of result.angle_images ?? []) {
    slides.push({ key: item.angle, label: ANGLE_LABELS[item.angle] ?? item.angle, url: item.image_url, error: item.error })
  }
  for (const angle of pendingAngles) {
    slides.push({ key: angle, label: ANGLE_LABELS[angle] ?? angle, pending: true })
  }
  return slides
}

// 활용 예시 게시글의 사진 목록. 고른 활용 예시마다 한 장이고, key와 이름은 활용 예시 그대로다.
// 예전 서버(usage_images 없음)는 한 장뿐이라 key를 'usage'로 둔다.
export function usageSlides(result) {
  if (!result.usage_images) return [{ key: 'usage', label: '활용 예시', url: result.image_url }]
  return result.usage_images.map((item) => ({ key: item.usage, label: item.usage, url: item.image_url, error: item.error }))
}
