// 가게 설정 "결과"에서 쓰는 계산: 로고에 넣을 글자, 로고 모양 목록, 소개글 정리.
// 화면 모양과 그림 그리기(storeLogo.js)는 들어 있지 않아서 브라우저 없이 테스트할 수 있다.
//
// 인스타그램 API로는 프로필(사진, 소개글)을 바꿀 수 없다(계정 정보는 읽기만 된다).
// 그래서 로고는 내려받고 소개글은 복사해서, 사장님이 인스타그램 앱의 "프로필 편집"에 직접 넣는다.
import { MAX_STORE_BIO } from './api/storeApi.js'

export const MAX_BIOS = 3

// 로고 모양. 지금은 가게 이름 글자를 코드로 그린다. 이미지 모델로 만든 로고가 준비되면 이 목록 대신 그 결과를 쓴다.
//   background: 바탕색, color: 글자색, ring: 글자 둘레 원의 색(없으면 그리지 않음)
export const LOGO_STYLES = [
  { id: 'navy', label: '남색', background: '#1f3a8a', color: '#ffffff', ring: null },
  { id: 'cream', label: '크림색', background: '#f6ecd9', color: '#3b2a1a', ring: '#3b2a1a' },
  { id: 'green', label: '초록색', background: '#1f6b4a', color: '#ffffff', ring: '#ffffff' },
  { id: 'white', label: '흰색', background: '#ffffff', color: '#1f2430', ring: '#1f2430' },
]

// 저장된 모양 이름으로 모양을 찾는다. 고른 적이 없거나 없어진 이름이면 첫 번째 모양
export function logoStyle(id) {
  return LOGO_STYLES.find((style) => style.id === id) ?? LOGO_STYLES[0]
}

// 로고에 넣을 글자를 줄 단위로 나눈다. 프로필 사진은 작게 보여서 글자가 많으면 읽을 수 없기 때문이다.
//   4자 이하: 한 줄 ("바다수산")
//   두 낱말이고 각각 6자 이하: 낱말마다 한 줄 ("바다수산 본점" → 바다수산 / 본점)
//   8자 이하: 반으로 나눠 두 줄 ("우리동네빵집" → 우리동 / 네빵집)
//   그보다 길면: 앞 두 글자만 ("바다")
export function logoLines(name) {
  const words = (name ?? '').trim().split(/\s+/).filter(Boolean).map((word) => [...word]) // 이모지도 한 글자로 센다
  const letters = words.flat()
  if (letters.length === 0) return []
  if (letters.length <= 4) return [letters.join('')]
  if (words.length === 2 && words.every((word) => word.length <= 6)) return words.map((word) => word.join(''))
  if (letters.length <= 8) {
    const half = Math.ceil(letters.length / 2)
    return [letters.slice(0, half).join(''), letters.slice(half).join('')]
  }
  return [letters.slice(0, 2).join('')]
}

// 내려받는 로고 파일 이름. 파일 이름에 쓸 수 없는 글자와 빈칸은 밑줄로 바꾼다.
export function logoFileName(name) {
  const safe = (name ?? '').trim().replace(/[\\/:*?"<>|\s]+/g, '_')
  return `${safe || 'store'}_logo.png`
}

// 소개글 후보를 화면에서 쓰는 모양으로 정리한다: 줄바꿈과 겹친 빈칸은 한 칸으로, 150자를 넘거나 겹치는 것은 빼고, 3개까지.
export function cleanBios(list) {
  const bios = []
  for (const item of Array.isArray(list) ? list : []) {
    if (typeof item !== 'string') continue
    const bio = item.trim().replace(/\s+/g, ' ')
    if (!bio || bio.length > MAX_STORE_BIO || bios.includes(bio)) continue
    bios.push(bio)
    if (bios.length === MAX_BIOS) break
  }
  return bios
}

// 서버 응답({ bios: [...] })에서 소개글 후보를 읽는다. 모양이 다르면 빈 목록
export function readBios(body) {
  return cleanBios(body?.bios)
}

// 예시 모드(서버 없음)의 소개글 후보. 입력한 가게 이름, 업종, 직접 쓴 소개로만 쓰고 적지 않은 사실은 지어내지 않는다.
// 분위기는 문장을 다르게 써야 반영할 수 있어서 예시에서는 쓰지 않는다.
export function sampleStoreBios({ name = '', category = '', bio = '' } = {}) {
  const shop = name.trim()
  if (!shop) return []
  const kind = category.trim()
  const own = bio.trim()
  return cleanBios([
    `${kind ? `${kind} ` : ''}${shop}입니다. 새로 들어온 소식을 게시글로 알려 드려요.`,
    own ? `${shop} | ${own}` : `${shop}에 오신 것을 환영합니다.${kind ? ` 동네 ${kind}입니다.` : ''}`,
    `${shop}${kind ? `, ${kind}` : ''}. 궁금한 점은 메시지로 물어봐 주세요.`,
  ])
}
