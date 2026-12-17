import { test } from 'node:test'
import assert from 'node:assert/strict'
import { startLogo, savedLogoId, logoPaths, requestLogo } from './logoApi.js'

test('가게 정보와 선택한 로고 모양을 한 번만 보낸다', async t => {
  const send = t.mock.method(globalThis, 'fetch', async () => Response.json({ logo_id: 'abc' }, { status: 202 }))
  const logoOptions = { logo_type: 'symbol_with_text', colors: '남색', avoid: '줄무늬' }
  const store = { name: ' 바다수산 ', category: '수산물', bio: '안녕하세요', logoOptions }
  assert.deepEqual(await Promise.all([startLogo('/api', store), startLogo('/api', store)]), ['abc', 'abc'])
  assert.equal(send.mock.callCount(), 1)
  const [url, options] = send.mock.calls[0].arguments
  assert.equal(url, '/api/logos')
  assert.equal(options.method, 'POST')
  assert.deepEqual(Object.fromEntries(options.body), {
    store_name: '바다수산', category: '수산물', mood: '', note: '안녕하세요',
    logo_type: 'symbol_with_text', colors: '남색', avoid: '줄무늬',
  })
})

test('업종이 없으면 생성을 요청하지 않는다', async t => {
  const send = t.mock.method(globalThis, 'fetch', async () => {})
  await assert.rejects(startLogo('', { name: '바다', category: ' ' }), /업종/)
  assert.equal(send.mock.callCount(), 0)
})

test('모델이 꺼진 서버가 알려 준 이유를 보여 준다', async t => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '모델이 꺼졌습니다' }, { status: 409 }))
  await assert.rejects(requestLogo('/logos'), { status: 409, message: '모델이 꺼졌습니다' })
})

test('현재 작업에서 완성된 후보만 내려받는다', () => {
  const paths = [0, 1, 2, 3].map(n => '/logos/abc/candidates/' + n + '.png')
  const candidates = paths.map(image_url => ({ image_url }))
  assert.deepEqual(logoPaths({ logo_id: 'abc', candidates }), paths)
  assert.throws(() => logoPaths({ logo_id: 'other', candidates }))
  assert.throws(() => logoPaths({ logo_id: 'abc', candidates: [] }))
})

test('같은 입력은 작업 번호를 이어 쓰고 색 변경과 다시 만들기는 새로 요청한다', async t => {
  const data = new Map()
  globalThis.localStorage = { getItem: key => data.get(key), setItem: (key, value) => data.set(key, value) }
  t.after(() => { delete globalThis.localStorage })
  let count = 0
  t.mock.method(globalThis, 'fetch', async () => Response.json({ logo_id: String(++count) }))
  const store = { name: '바다', category: '수산물' }
  assert.equal(savedLogoId('/api', store), null)
  assert.equal(await startLogo('/api', store), '1')
  assert.equal(savedLogoId('/api', { ...store, logoPath: '/photo' }), '1')
  assert.equal(await startLogo('/api', { ...store, logoPath: '/photo' }), '1')
  store.logoOptions = { colors: '금색' }
  assert.equal(savedLogoId('/api', store), null)
  assert.equal(await startLogo('/api', store), '2')
  assert.equal(await startLogo('/api', store, true), '3')
})
