import { logoFileName } from '../storeProfile.js'
import { downloadImage } from './downloadImage.js'

async function renderPng(image, color) {
  const canvas = document.createElement('canvas')
  canvas.width = image.width
  canvas.height = image.height
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = color
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(image, 0, 0)
  const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!png) throw new Error('로고 이미지를 변환하지 못했습니다.')
  return png
}

// 인스타그램 프로필에 바로 올릴 수 있도록 투명 원본에 흰 배경을 깐 PNG 한 장을 저장한다.
export function downloadLogo(url, name) {
  return downloadImage(url, logoFileName(name), async original => {
    const image = await createImageBitmap(original)
    try {
      return await renderPng(image, '#ffffff')
    } finally {
      image.close()
    }
  })
}
