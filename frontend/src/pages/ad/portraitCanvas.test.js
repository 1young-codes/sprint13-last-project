import test from 'node:test'
import { refineMatte } from './portraitMatte.js'
import assert from 'node:assert/strict'
import { project, initial, phoneOverlay, detectPhone, validPhone } from './portraitCanvas.js'

test('인물의 중심은 기울이거나 회전해도 고정된다', () => {
  const image = {width:400, height:600}
  const layer = {...initial.person, yaw:32, pitch:25, rotation:90}
  assert.deepEqual(project({x:200,y:300}, layer, image), {x:layer.x,y:layer.y})
  assert.deepEqual(project({x:400,y:300}, {...layer,yaw:0,pitch:0}, image),
    {x:layer.x, y:layer.y+layer.w/2})
  assert.equal(phoneOverlay(image, image, [{x:0,y:0}]), null)
})

test('어두운 세로 화면을 찾고 투명 배경과 잘못된 모서리는 제외한다', () => {
  const data = new Uint8ClampedArray(200*240*4)
  const image = {data, width:200, height:240}
  assert.deepEqual(detectPhone(image), [])
  for (let x=40;x<80;x++) for(let y=110;y<200;y++) data[(y*200+x)*4+3]=255
  const corners = detectPhone(image)
  assert.deepEqual(corners,[{x:41,y:111},{x:78,y:111},{x:78,y:198},{x:41,y:198}])
  assert.equal(validPhone(corners),true)
  assert.equal(validPhone(corners.reverse()),false)
  assert.equal(validPhone(corners.slice(1)),false)
})

test('흰 배경에 섞인 머리카락의 색을 복구하고 내부의 흰 셔츠는 보존한다', () => {
  const row=[255,255,255,255,255,140,25,25,25,25,255,255,255]
  const data=new Uint8ClampedArray(row.flatMap(n=>[n,n,n,255]))
  const mask=new Uint8ClampedArray(row.flatMap((_,i)=>[0,0,0,i<4?0:255]))
  refineMatte({data,width:row.length,height:1},mask)
  assert.equal(data[4*4+3],0)
  assert.ok(data[5*4+3]>100 && data[5*4+3]<155)
  assert.equal(data[5*4],25)
  assert.deepEqual([...data.slice(40,44)],[255,255,255,255])
})

test('배경과 옷 색이 같으면 기존 투명도를 유지한다', () => {
  const data=new Uint8ClampedArray(48).fill(255)
  const mask=new Uint8ClampedArray(48)
  mask.fill(255,24)
  refineMatte({data,width:12,height:1},mask)
  assert.deepEqual(data.filter((_,i)=>i%4===3),mask.filter((_,i)=>i%4===3))
})

test('머리카락과 배경 사이의 피부색은 회색 배경으로 제거하지 않는다', () => {
  const gray=[200,200,200,255], skin=[240,174,140,255], hair=[25,25,25,255]
  const data=new Uint8ClampedArray([gray,gray,gray,gray,skin,hair,hair,hair,hair].flat())
  const mask=new Uint8ClampedArray(data.length)
  mask.fill(255,16)
  refineMatte({data,width:9,height:1},mask)
  assert.deepEqual([...data.slice(16,20)],skin)
})
