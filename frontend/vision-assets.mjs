import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile, cp } from 'node:fs/promises'

const folder = 'public/vision'
await mkdir(folder, { recursive: true })
await cp('node_modules/@mediapipe/tasks-vision/wasm', folder + '/wasm', { recursive: true })
const assets = [
  ['face.task', 'face_landmarker/face_landmarker/float16/1/face_landmarker.task', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'],
  ['person.tflite', 'image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite', '191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b'],
]
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
for (const [name, url, sha] of assets) {
  const file = folder + '/' + name
  const saved = await readFile(file).catch(() => null)
  if (saved && hash(saved) === sha) continue
  const res = await fetch('https://storage.googleapis.com/mediapipe-models/' + url)
  const bytes = new Uint8Array(await res.arrayBuffer())
  if (!res.ok || hash(bytes) !== sha) throw Error(name + ' 모델을 확인할 수 없습니다.')
  await writeFile(file, bytes)
}
