import test from 'node:test'
import assert from 'node:assert/strict'
import { project, initial, withPhone } from './portraitCanvas.js'

test('인물의 중심은 기울이거나 회전해도 고정된다', () => {
  const image = {width:400, height:600}
  const layer = {...initial.person, yaw:32, pitch:25, rotation:90}
  assert.deepEqual(project({x:200,y:300}, layer, image), {x:layer.x,y:layer.y})
  assert.deepEqual(project({x:400,y:300}, {...layer,yaw:0,pitch:0}, image),
    {x:layer.x, y:layer.y+layer.w/2})
  assert.equal(withPhone(image, image, [{x:0,y:0}]), image)
})
