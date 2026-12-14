// 가게 이름 글자로 프로필 사진용 로고를 브라우저에서 그린다 (서버를 거치지 않는다).
// 글자 나누기와 모양 목록은 storeProfile.js에 있고, 이 파일은 그리기와 내려받기만 맡는다.
import { logoFileName, logoLines, logoStyle } from './storeProfile.js'

export const LOGO_SIZE = 1080 // 내려받는 로고 한 변(픽셀). 인스타그램 정사각형 사진 크기와 같다
const FONT = "'Pretendard', 'Apple SD Gothic Neo', 'Malgun Gothic', system-ui, sans-serif" // index.css의 글꼴과 같다

// canvas(정사각형)에 로고를 그린다.
// 인스타그램은 프로필 사진을 동그랗게 잘라 보여 주므로, 글자는 가운데 원 안(가로 62%, 세로 50%)에 들어오게 크기를 줄인다.
export function drawLogo(canvas, name, styleId) {
  const size = canvas.width
  const ctx = canvas.getContext('2d')
  const style = logoStyle(styleId)
  const lines = logoLines(name)

  ctx.fillStyle = style.background
  ctx.fillRect(0, 0, size, size)
  if (style.ring) {
    ctx.strokeStyle = style.ring
    ctx.lineWidth = size * 0.012
    ctx.beginPath()
    ctx.arc(size / 2, size / 2, size * 0.42, 0, Math.PI * 2)
    ctx.stroke()
  }
  if (lines.length === 0) return

  ctx.fillStyle = style.color
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  let fontSize = size * 0.34
  for (;;) {
    ctx.font = `700 ${fontSize}px ${FONT}`
    const widest = Math.max(...lines.map((line) => ctx.measureText(line).width))
    const fits = widest <= size * 0.62 && fontSize * 1.2 * lines.length <= size * 0.5
    if (fits || fontSize <= size * 0.06) break
    fontSize *= 0.94
  }
  const lineHeight = fontSize * 1.2
  const top = size / 2 - (lineHeight * (lines.length - 1)) / 2
  lines.forEach((line, index) => ctx.fillText(line, size / 2, top + lineHeight * index))
}

// 로고를 PNG 주소(data URL)로 만든다. 미리보기는 작게(size), 내려받기는 LOGO_SIZE로 그린다.
export function logoDataUrl(name, styleId, size = LOGO_SIZE) {
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  drawLogo(canvas, name, styleId)
  return canvas.toDataURL('image/png')
}

// 로고 PNG(1080×1080)를 내려받게 한다.
export function downloadLogo(name, styleId) {
  const link = document.createElement('a')
  link.href = logoDataUrl(name, styleId)
  link.download = logoFileName(name)
  document.body.appendChild(link)
  link.click()
  link.remove()
}
