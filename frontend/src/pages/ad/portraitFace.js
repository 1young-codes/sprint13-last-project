import { canvas, loadImage } from './portraitCanvas.js'
import { refineMatte } from './portraitMatte.js'
import { API_URL } from '../../api/postApi.js'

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
  return { face, mask }
}

function landmarks(face, photo, name) {
  const points = face.detect(photo).faceLandmarks
  if (points.length !== 1) throw Error(name + '에서 한 명의 얼굴이 선명하게 보이는 사진을 골라 주세요.')
  return points[0].map(({x,y}) => ({x:x*photo.width,y:y*photo.height}))
}

// 셀카에서 어깨와 배경을 줄이고 머리카락까지 넉넉하게 남긴다.
function headCrop(photo, points) {
  const size=Math.max(Math.abs(points[454].x-points[234].x), Math.abs(points[152].y-points[10].y))
  const cx=(points[454].x+points[234].x)/2
  const cy=(points[10].y+points[152].y)/2
  const left=Math.max(0,cx-size), top=Math.max(0,cy-size*1.2)
  const w=Math.min(photo.width,cx+size)-left, h=Math.min(photo.height,cy+size*.85)-top
  const crop=canvas(Math.round(w),Math.round(h))
  crop.getContext('2d').drawImage(photo,-left,-top)
  return crop
}

async function replaceHead(selfie,reference,face,onProgress) {
  if(!API_URL) throw Error('머리 합성은 서버 연결이 필요해요.')
  const head=headCrop(selfie,landmarks(face,selfie,'셀카'))
  landmarks(face,reference,'참조 사진')
  const body=new FormData()
  for(const [name,image] of [['selfie',head],['reference',reference]]){
    const blob=await new Promise(resolve=>image.toBlob(resolve,'image/jpeg',.97))
    if(!blob) throw Error('사진을 준비하지 못했어요.')
    body.append(name,blob,name+'.jpg')
  }
  return streamImage('/portrait/head',body,onProgress)
}

export async function finishPoster(scene,onProgress){
  const body=new FormData()
  const blob=await new Promise(resolve=>scene.toBlob(resolve,'image/png'))
  if(!blob||!API_URL) throw Error('서버 연결과 포스터를 확인해 주세요.')
  body.append('scene',blob,'poster.png')
  return streamImage('/portrait/finish',body,onProgress)
}

async function streamImage(path,body,onProgress) {
  const res=await fetch(API_URL+path,{method:'POST',body})
  if(!res.ok) throw Error((await res.json()).detail||'합성을 시작하지 못했어요.')
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending=''
  for(;;){
    const {done,value}=await reader.read()
    if(done) throw Error('합성 중 서버 연결이 끊겼어요.')
    const lines=(pending+value).split('\n')
    pending=lines.pop()
    for(const line of lines){
      if(!line) continue
      const event=JSON.parse(line)
      if(event.error) throw Error(event.error)
      if(event.image) return loadImage('data:image/png;base64,'+event.image)
      onProgress(event)
    }
  }
}

export async function portrait(selfie,reference,cutout,onProgress) {
  if(!selfie) throw Error('인물 사진을 골라 주세요.')
  if(!cutout && !reference) return selfie
  models ??= setup().catch(e=>{models=null; throw e})
  const tools=await models
  const source=reference ? await replaceHead(selfie,reference,tools.face,onProgress) : selfie
  const result=canvas(source.width,source.height), ctx=result.getContext('2d')
  ctx.drawImage(source,0,0)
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
      const full=canvas(source.width,source.height).getContext('2d')
      full.drawImage(alpha,0,0,source.width,source.height)
      const photo=ctx.getImageData(0,0,source.width,source.height)
      refineMatte(photo,full.getImageData(0,0,source.width,source.height).data)
      ctx.putImageData(photo,0,0)
    })
  }
  return result
}
