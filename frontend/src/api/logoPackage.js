import { zipSync } from 'fflate'
import { logoFileName } from '../storeProfile.js'
import { downloadImage } from './downloadImage.js'

async function renderPng(image, color, size = image.width) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = color
  ctx.fillRect(0, 0, size, size)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(image, 0, 0, size, size)
  const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'))
  return new Uint8Array(await png.arrayBuffer())
}

// 서버에서 받은 정사각형 투명 원본은 다시 인코딩하지 않는다.
export function downloadLogoPackage(url, name) {
  const folder = logoFileName(name).slice(0, -4)
  return downloadImage(url, folder + '.zip', async original => {
    const files = { '투명.png': new Uint8Array(await original.arrayBuffer()) }
    const image = await createImageBitmap(original)
    try {
      for (const [label, color] of [['밝은배경', '#ffffff'], ['어두운배경', '#181818']]) {
        files[label + '.png'] = await renderPng(image, color)
        files['프로필/' + label + '_320.png'] = await renderPng(image, color, 320)
      }
    } finally {
      image.close()
    }
    return new Blob([zipSync({ [folder]: files }, { level: 0 })], { type: 'application/zip' })
  })
}
