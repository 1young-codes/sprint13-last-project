import { canvas, triangle } from './portraitCanvas.js'

let models
async function setup() {
  const { FaceLandmarker, FilesetResolver, ImageSegmenter } = await import('@mediapipe/tasks-vision')
  const files = await FilesetResolver.forVisionTasks('/vision/wasm')
  const face = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/vision/face.task' }, numFaces: 2,
  })
  const mask = await ImageSegmenter.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/vision/person.tflite' }, outputConfidenceMasks: true,
  })
  return { face, mask, mesh: FaceLandmarker.FACE_LANDMARKS_TESSELATION }
}

function landmarks(face, photo, name) {
  const points = face.detect(photo).faceLandmarks
  if (points.length !== 1) throw Error(name + '에서 한 명의 얼굴이 선명하게 보이는 사진을 골라 주세요.')
  return points[0].map(({x,y}) => ({x:x*photo.width,y:y*photo.height}))
}

function faceLayer(selfie, reference, {face,mesh}) {
  const from=landmarks(face,selfie,'셀카'), to=landmarks(face,reference,'참조 사진')
  const layer=canvas(reference.width,reference.height), ctx=layer.getContext('2d')
  for(let i=0;i<mesh.length;i+=3) {
    const ids=mesh.slice(i,i+3).map(e=>e.start)
    triangle(ctx,selfie,ids.map(k=>from[k]),ids.map(k=>to[k]))
  }
  // 가장자리만 부드럽게 섞어 머리카락과 귀는 참조 사진에 남긴다.
  const w=Math.abs(to[454].x-to[234].x), h=Math.abs(to[152].y-to[10].y)
  ctx.globalCompositeOperation='destination-in'
  ctx.translate((to[454].x+to[234].x)/2,(to[10].y+to[152].y)/2)
  ctx.rotate(Math.atan2(to[263].y-to[33].y,to[263].x-to[33].x))
  ctx.scale(Math.max(1,w*.5),Math.max(1,h*.52))
  const grad=ctx.createRadialGradient(0,0,.68,0,0,1)
  grad.addColorStop(0,'white')
  grad.addColorStop(1,'transparent')
  ctx.fillStyle=grad
  ctx.fillRect(-2,-2,4,4)
  return layer
}

export async function portrait(selfie,reference,cutout) {
  const source=reference||selfie
  if(!source) throw Error('인물 사진을 골라 주세요.')
  if(!cutout && !reference) return source
  models ??= setup().catch(e=>{models=null; throw e})
  const tools=await models
  const result=canvas(source.width,source.height), ctx=result.getContext('2d')
  ctx.drawImage(source,0,0)
  if(reference && selfie) ctx.drawImage(faceLayer(selfie,reference,tools),0,0)
  if(cutout) {
    tools.mask.segment(source, res=>{
      const m=res.confidenceMasks[0], values=m.getAsFloat32Array()
      const alpha=canvas(m.width,m.height), a=alpha.getContext('2d')
      const pixels=a.createImageData(m.width,m.height)
      let visible=0
      for(let i=0;i<values.length;i++) {
        const v=(values[i]-.20)/.6
        pixels.data[4*i+3]=255*v
        if(v>.5) visible++
      }
      if(visible<values.length*.01) throw Error('인물을 찾지 못했어요. 배경 제거를 끄거나 다른 사진을 골라 주세요.')
      a.putImageData(pixels,0,0)
      ctx.globalCompositeOperation='destination-in'
      ctx.drawImage(alpha,0,0,source.width,source.height)
    })
  }
  return result
}
