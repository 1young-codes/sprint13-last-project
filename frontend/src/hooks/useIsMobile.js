import { useState } from 'react'

// 휴대폰 화면인지 알려 준다. 처음 열 때 한 번만 정한다.
//   - 폭 600픽셀 이하면 휴대폰 (index.css의 휴대폰 배치와 같은 기준)
//   - 손가락으로 누르는 화면이면서 폭 950픽셀 이하여도 휴대폰 (휴대폰을 가로로 돌려서 연 경우)
// 열어 둔 뒤에는 바꾸지 않는다. 틀이 바뀌면 게시글 만들기 화면이 새로 그려져서 만드는 중이던 작업 화면이 사라지기 때문이다.
// 창 크기를 바꿔도 칸 배치는 index.css가 폭에 맞춰 바꿔 준다.
export const MOBILE_QUERY = '(max-width: 600px), (pointer: coarse) and (max-width: 950px)'

function detect() {
  return typeof window !== 'undefined' && window.matchMedia?.(MOBILE_QUERY).matches === true
}

export function useIsMobile() {
  const [isMobile] = useState(detect)
  return isMobile
}
