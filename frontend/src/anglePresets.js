// 카메라 각도 프리셋. id는 models/generative_ai/camera_angle_presets/angle_presets.toml, 서버의 GET /presets와 같다.
// (검증용 original은 빼고, 아무것도 고르지 않으면 원본 그대로 간다는 팀 결정을 따른다.)
export const ANGLE_PRESETS = [
  { id: 'wide_angle', label: '광각' },
  { id: 'ultra_wide', label: '초광각' },
  { id: 'telephoto', label: '망원' },
  { id: 'dutch_angle', label: '더치 앵글' },
  { id: 'tilt_up', label: '위로 기울이기' },
  { id: 'tilt_down', label: '아래로 기울이기' },
  { id: 'pan_left', label: '왼쪽으로 돌리기' },
  { id: 'pan_right', label: '오른쪽으로 돌리기' },
  { id: 'fisheye', label: '어안 렌즈' },
  { id: 'low_angle', label: '올려다보기' },
  { id: 'high_angle', label: '내려다보기' },
  { id: 'three_quarter_left', label: '왼쪽 비스듬히' },
  { id: 'three_quarter_right', label: '오른쪽 비스듬히' },
]

export const ANGLE_LABELS = Object.fromEntries(ANGLE_PRESETS.map((preset) => [preset.id, preset.label]))

// 실제 모델 서버 측정 (상훈님)
//   11/27 (#24, 도미 사진): 각도 없음 18.3초
//   11/30 (#38): 활용 예시 사진 포함 각도 없음 304.7초
//   11/30: 각도 1개(low_angle) + 활용 예시 사진 400.7초 = 각도 약 84초 + 활용 예시 사진 291.0초(모델 내렸다 올리기 47.1초 포함)
//          + 문구와 해시태그 10.6초
// 대표 사진 보정, 문구, 해시태그까지 걸리는 대략적인 시간(초)
export const BASE_SECONDS = 20
// 활용 예시 사진에 더해지는 시간(초). 서버가 작업마다 usage_photo로 알려 준다(#38). 20 + 285 = 305초 ≈ 실측 304.7초
export const USAGE_PHOTO_SECONDS = 285
// 활용 예시가 하나 늘 때마다 더해지는 시간(초). 생성 모델은 한 번만 불러오고 한 장씩 더 그린다.
// 12/7 실제 서버(도미, 각도 없음): 활용 예시 3개 456초, 1개 304.7초(11/30) → 하나당 약 75초
export const SECONDS_PER_EXTRA_USAGE = 75
// 활용 예시 사진 단계에 걸리는 시간(초). count: 고른 활용 예시 수
export function usagePhotoSeconds(count = 1) {
  return USAGE_PHOTO_SECONDS + Math.max(0, count - 1) * SECONDS_PER_EXTRA_USAGE
}
// 각도 한 장에 더해지는 시간(초). 실측 약 84초. 모델을 내렸다 올리는 시간은 요청마다 한 번이라 위 시간에 이미 들어 있다.
export const SECONDS_PER_ANGLE = 85

// 다시 만들기에 걸리는 대략적인 시간(초). 12/2 실제 서버: 각도 76.5초, 활용 예시 사진 291초,
// 문구 13.3~13.6초(해시태그 포함). 줄을 기다리는 시간은 뺀 값이다.
export function redoSeconds({ kind, post }) {
  if (kind !== 'photo') return 15
  if (post === 'usage_example') return USAGE_PHOTO_SECONDS
  return SECONDS_PER_ANGLE
}

// 걸리는 시간을 "약 15초", "약 1분 30초", "약 5분"처럼 쓴다
export function formatDuration(seconds) {
  if (seconds < 60) return `약 ${Math.round(seconds)}초`
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round((seconds % 60) / 10) * 10
  return rest >= 30 && minutes < 3 ? `약 ${minutes}분 30초` : `약 ${Math.round(seconds / 60)}분`
}

// 고른 각도 수와 활용 예시 수로 예상 시간을 "약 N분"으로 알려준다. 분은 반올림한다(305초 → 약 5분, 390초 → 약 7분).
//   usagePhoto: 활용 예시 사진을 만드는지. 만들기 전(입력 화면)에는 알 수 없어서 만든다고 본다.
//   usageCount: 고른 활용 예시 수. 하나마다 사진을 한 장씩 만든다.
export function estimateMinutes(angleCount, { usagePhoto = true, usageCount = 1 } = {}) {
  const seconds = BASE_SECONDS + (usagePhoto ? usagePhotoSeconds(usageCount) : 0) + angleCount * SECONDS_PER_ANGLE
  return Math.max(1, Math.round(seconds / 60))
}
