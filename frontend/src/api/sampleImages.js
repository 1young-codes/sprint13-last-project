// 예시 모드(서버 없음)에서 각도 사진과 활용 예시 사진 자리에 넣을 그림을 브라우저에서 그린다.
// 진짜 모델 결과가 아니라 "이 자리에 이런 사진이 온다"를 보여 주는 그림이라, 왼쪽 아래에 '예시' 표시를 넣는다.
// 시연 중 서버가 안 될 때도 넘겨 보기, 체크 끄기, 다시 만들기, 게시를 같은 흐름으로 보여 줄 수 있다.

const MAX_SIDE = 1080

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = reject
    image.src = url
  })
}

function toObjectUrl(canvas) {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob ? URL.createObjectURL(blob) : null), 'image/jpeg', 0.88)
  })
}

function makeCanvas(width, height) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  return [canvas, canvas.getContext('2d')]
}

// 같은 각도도 다시 만들 때마다(version) 조금 다르게 보이도록 쓰는 고정 난수 (-1 ~ 1)
function jitter(seed) {
  const x = Math.sin(seed * 12.9898) * 43758.5453
  return (x - Math.floor(x)) * 2 - 1
}

// 각도 이름에 맞춰 대략 그렇게 보이게 확대, 기울기, 이동을 정한다. 진짜 각도 모델과는 다르다.
//   zoom: 확대 배율, rotate: 돌리는 각도(도), skew: 비스듬함, dx·dy: 이동(그림 크기 대비), squash: 세로 눌림
const ANGLE_LOOKS = {
  wide_angle: { zoom: 0.85 },
  ultra_wide: { zoom: 0.72 },
  telephoto: { zoom: 1.45 },
  dutch_angle: { zoom: 1.15, rotate: 12 },
  tilt_up: { zoom: 1.15, dy: 0.08 },
  tilt_down: { zoom: 1.15, dy: -0.08 },
  pan_left: { zoom: 1.2, dx: 0.1 },
  pan_right: { zoom: 1.2, dx: -0.1 },
  fisheye: { zoom: 0.8, squash: 0.92 },
  low_angle: { zoom: 1.15, squash: 1.12, dy: -0.04 },
  high_angle: { zoom: 1.1, squash: 0.86, dy: 0.04 },
  three_quarter_left: { zoom: 1.1, skew: 0.16 },
  three_quarter_right: { zoom: 1.1, skew: -0.16 },
}

function drawBlurredBackground(ctx, image, width, height) {
  const scale = Math.max(width / image.width, height / image.height) * 1.1
  ctx.save()
  ctx.filter = 'blur(28px) brightness(0.95)'
  ctx.drawImage(image, (width - image.width * scale) / 2, (height - image.height * scale) / 2, image.width * scale, image.height * scale)
  ctx.restore()
}

// 왼쪽 아래에 둔다 (왼쪽 위는 피드의 '새 게시물' 표시와 겹친다)
// 결과 카드와 피드는 사진의 가운데 정사각형만 보여 주므로, 세로·가로 사진에서도 잘리지 않게 그 안쪽에 그린다.
// 내 피드 칸은 세로로 긴 3:4로 자르므로(AD-89), 정사각형과 3:4 둘 다에서 보이는 가운데 영역 안에 그린다.
function drawBadge(ctx, text, width, height) {
  const safeWidth = Math.min(width, height * 0.75)
  const safeHeight = Math.min(width, height)
  const left = (width - safeWidth) / 2
  const bottom = (height + safeHeight) / 2
  const size = Math.round(Math.min(width, height) * 0.032)
  ctx.save()
  ctx.font = `600 ${size}px system-ui, sans-serif`
  const padX = size * 0.7
  const boxW = ctx.measureText(text).width + padX * 2
  const boxH = size * 1.8
  const x = left + size
  const y = bottom - size - boxH
  ctx.fillStyle = 'rgba(0, 0, 0, 0.55)'
  ctx.beginPath()
  ctx.roundRect(x, y, boxW, boxH, boxH / 2)
  ctx.fill()
  ctx.fillStyle = '#fff'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, x + padX, y + boxH / 2)
  ctx.restore()
}

// 각도 사진 자리에 넣을 그림. 원본 사진과 같은 비율로 그린다.
//   label: 각도의 한국어 이름, version: 다시 만든 횟수 (1부터)
export async function drawAngleImage(photoUrl, angle, label, version = 1) {
  const image = await loadImage(photoUrl)
  const ratio = Math.min(1, MAX_SIDE / Math.max(image.width, image.height))
  const width = Math.round(image.width * ratio)
  const height = Math.round(image.height * ratio)
  const [canvas, ctx] = makeCanvas(width, height)

  const look = ANGLE_LOOKS[angle] ?? { zoom: 1.1 }
  const seed = angle.length * 31 + version * 7
  const extra = version > 1 ? 1 : 0.3 // 다시 만들면 눈에 띄게 달라지도록
  const zoom = (look.zoom ?? 1) * (1 + 0.06 * jitter(seed) * extra)
  const rotate = ((look.rotate ?? 0) + 4 * jitter(seed + 1) * extra) * (Math.PI / 180)
  const dx = ((look.dx ?? 0) + 0.04 * jitter(seed + 2) * extra) * width
  const dy = ((look.dy ?? 0) + 0.04 * jitter(seed + 3) * extra) * height

  drawBlurredBackground(ctx, image, width, height)
  ctx.save()
  ctx.translate(width / 2 + dx, height / 2 + dy)
  ctx.rotate(rotate)
  ctx.transform(1, 0, look.skew ?? 0, 1, 0, 0)
  ctx.scale(zoom, zoom * (look.squash ?? 1))
  if (zoom < 1) {
    ctx.shadowColor = 'rgba(0, 0, 0, 0.35)'
    ctx.shadowBlur = 40
  }
  ctx.drawImage(image, -width / 2, -height / 2, width, height)
  ctx.restore()

  drawBadge(ctx, `예시 · ${label}`, width, height)
  return toObjectUrl(canvas)
}

// 활용 예시 사진 자리에 넣을 그림: 따뜻한 식탁 배경 위 접시에 제품 사진을 올린 정사각형 그림
//   usageExample: 사장님이 고른 활용 예시, version: 다시 만든 횟수 (1부터). 다시 만들면 배경 색이 바뀐다.
const TABLE_COLORS = [
  ['#f6ead8', '#c79a6b'],
  ['#eef1e6', '#8f9f78'],
  ['#f3e4e1', '#b98276'],
  ['#e8eef3', '#7f97ab'],
]

export async function drawUsageImage(photoUrl, usageExample, version = 1) {
  const image = await loadImage(photoUrl)
  const size = MAX_SIDE
  const [canvas, ctx] = makeCanvas(size, size)
  const [wall, table] = TABLE_COLORS[(version - 1) % TABLE_COLORS.length]

  // 벽과 식탁
  ctx.fillStyle = wall
  ctx.fillRect(0, 0, size, size)
  const tableTop = size * 0.42
  const wood = ctx.createLinearGradient(0, tableTop, 0, size)
  wood.addColorStop(0, table)
  wood.addColorStop(1, '#3e2c20')
  ctx.fillStyle = wood
  ctx.fillRect(0, tableTop, size, size - tableTop)

  // 접시
  const cx = size / 2 + size * 0.05 * jitter(version)
  const cy = size * 0.64
  const plateR = size * 0.36
  ctx.save()
  ctx.shadowColor = 'rgba(0, 0, 0, 0.35)'
  ctx.shadowBlur = 50
  ctx.shadowOffsetY = 20
  ctx.fillStyle = '#fbfaf7'
  ctx.beginPath()
  ctx.ellipse(cx, cy, plateR, plateR * 0.62, 0, 0, Math.PI * 2)
  ctx.fill()
  ctx.restore()

  // 제품 사진을 접시 위에 둥글게
  const photoR = plateR * 0.78
  ctx.save()
  ctx.beginPath()
  ctx.ellipse(cx, cy, photoR, photoR * 0.62, 0, 0, Math.PI * 2)
  ctx.clip()
  const scale = Math.max((photoR * 2) / image.width, (photoR * 1.24) / image.height)
  ctx.drawImage(image, cx - (image.width * scale) / 2, cy - (image.height * scale) / 2, image.width * scale, image.height * scale)
  ctx.restore()

  // 활용 예시 이름
  ctx.save()
  ctx.fillStyle = 'rgba(62, 44, 32, 0.85)'
  ctx.font = `700 ${Math.round(size * 0.06)}px system-ui, sans-serif`
  ctx.textAlign = 'center'
  ctx.fillText(usageExample || '활용 예시', size / 2, size * 0.24, size * 0.85)
  ctx.restore()

  drawBadge(ctx, '예시 · 활용 예시 사진', size, size)
  return toObjectUrl(canvas)
}

// 광고 자리에 넣을 그림 (광고 화면, #74). 진짜 레이어 광고가 아니라 "사진 + 큰 제목 + 품목·가격"을 겹친 흉내다.
// 고치기 요청에 따라 look이 바뀌어, 고친 결과가 눈에 보이게 한다. 크기는 계약(#80)처럼 1024x1024 정사각형.
//   look: { headline, footer, headlineScale, headlineColor, headlineFont, background, brightness, warm }
//     background: null(원래 사진 배경) 또는 [위 색, 아래 색], headlineFont: 'serif'면 명조 느낌, warm: 따뜻한 조명
const AD_SIZE = 1024

export async function drawAdImage(photoUrl, look) {
  const image = await loadImage(photoUrl)
  const [canvas, ctx] = makeCanvas(AD_SIZE, AD_SIZE)

  if (look.background) {
    const sky = ctx.createLinearGradient(0, 0, 0, AD_SIZE)
    sky.addColorStop(0, look.background[0])
    sky.addColorStop(1, look.background[1])
    ctx.fillStyle = sky
    ctx.fillRect(0, 0, AD_SIZE, AD_SIZE)
  } else {
    drawBlurredBackground(ctx, image, AD_SIZE, AD_SIZE)
  }

  // 제품 사진은 가운데에 둥근 네모로
  const box = AD_SIZE * 0.56
  const x = (AD_SIZE - box) / 2
  const y = AD_SIZE * 0.25
  ctx.save()
  ctx.filter = `brightness(${look.brightness ?? 1})`
  ctx.shadowColor = 'rgba(0, 0, 0, 0.3)'
  ctx.shadowBlur = 40
  ctx.beginPath()
  ctx.roundRect(x, y, box, box, 32)
  ctx.clip()
  const scale = Math.max(box / image.width, box / image.height)
  ctx.drawImage(image, x + (box - image.width * scale) / 2, y + (box - image.height * scale) / 2, image.width * scale, image.height * scale)
  ctx.restore()

  // 따뜻한 조명: 위쪽에서 주황빛이 번지게
  if (look.warm) {
    const glow = ctx.createRadialGradient(AD_SIZE * 0.5, 0, 0, AD_SIZE * 0.5, 0, AD_SIZE)
    glow.addColorStop(0, 'rgba(255, 190, 110, 0.45)')
    glow.addColorStop(1, 'rgba(255, 190, 110, 0)')
    ctx.fillStyle = glow
    ctx.fillRect(0, 0, AD_SIZE, AD_SIZE)
  }

  // 제목
  const family = look.headlineFont === 'serif' ? 'Georgia, "Noto Serif KR", serif' : 'system-ui, sans-serif'
  ctx.save()
  ctx.fillStyle = look.headlineColor ?? '#1f2a44'
  ctx.font = `800 ${Math.round(AD_SIZE * 0.07 * (look.headlineScale ?? 1))}px ${family}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(look.headline || '오늘의 추천', AD_SIZE / 2, AD_SIZE * 0.14, AD_SIZE * 0.9)
  ctx.restore()

  // 아래쪽 품목·가격 띠
  if (look.footer) {
    ctx.save()
    ctx.fillStyle = 'rgba(255, 255, 255, 0.88)'
    ctx.beginPath()
    ctx.roundRect(AD_SIZE * 0.18, AD_SIZE * 0.85, AD_SIZE * 0.64, AD_SIZE * 0.075, 999)
    ctx.fill()
    ctx.fillStyle = '#1f2a44'
    ctx.font = `700 ${Math.round(AD_SIZE * 0.034)}px system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(look.footer, AD_SIZE / 2, AD_SIZE * 0.888, AD_SIZE * 0.6)
    ctx.restore()
  }

  drawBadge(ctx, '예시 · 광고', AD_SIZE, AD_SIZE)
  return toObjectUrl(canvas)
}

// 올린 사진을 작은 data 주소로 줄인다. 예시 모드가 새로고침 뒤에도 광고를 다시 그릴 수 있게 브라우저에 적어 둘 때 쓴다
export async function shrinkPhoto(file, maxSide = 720) {
  const url = URL.createObjectURL(file)
  try {
    const image = await loadImage(url)
    const scale = Math.min(1, maxSide / Math.max(image.width, image.height))
    const [canvas, ctx] = makeCanvas(Math.round(image.width * scale), Math.round(image.height * scale))
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/jpeg', 0.85)
  } finally {
    URL.revokeObjectURL(url)
  }
}
