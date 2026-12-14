import { beforeEach, test } from 'node:test'
import assert from 'node:assert/strict'
import { clearFeed, loadFeed, publishPosts } from './feedApi.js'

const KEY = 'store-sns.feed'
const PHOTO = 'data:image/jpeg;base64,AAAA' // 이미 작은 사진(data 주소)이면 줄이지 않고 그대로 저장한다

// 브라우저 저장소를 흉내 낸다. limit을 주면 그 글자 수를 넘는 저장은 실패한다(저장 공간이 모자란 브라우저).
function fakeStorage({ limit = Infinity } = {}) {
  const data = new Map()
  return {
    getItem: (key) => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => {
      if (String(value).length > limit) throw new Error('저장 공간이 모자랍니다')
      data.set(key, String(value))
    },
    removeItem: (key) => data.delete(key),
  }
}

function sampleResult({ caption = '문구', usageImages } = {}) {
  return {
    productName: '자연산 도미',
    productImages: [PHOTO, PHOTO],
    product: { caption: `제품 ${caption}`, hashtags: ['#도미'] },
    usage: {
      caption: `활용 ${caption}`,
      hashtags: ['#구이'],
      image_url: PHOTO,
      ...(usageImages ? { usage_images: usageImages } : {}),
    },
  }
}

beforeEach(() => {
  globalThis.localStorage = fakeStorage()
})

test('피드 불러오기: 저장한 적이 없거나 저장소가 망가졌으면 빈 목록', () => {
  assert.deepEqual(loadFeed(), [])
  localStorage.setItem(KEY, '{망가진')
  assert.deepEqual(loadFeed(), [])
  localStorage.setItem(KEY, '{"목록이": "아님"}')
  assert.deepEqual(loadFeed(), [])
})

test('게시: 게시글 2개를 넣고, 활용 예시가 맨 앞 제품 소개가 그다음이다', async () => {
  const feed = await publishPosts(sampleResult())
  assert.deepEqual(feed.map((post) => post.kind), ['usage', 'product'])
  assert.deepEqual(feed.map((post) => post.caption), ['활용 문구', '제품 문구'])
  assert.deepEqual(feed.map((post) => post.hashtags), [['#구이'], ['#도미']])
  assert.deepEqual(feed.map((post) => post.images.length), [1, 2]) // 활용 예시 한 장(예전 서버), 제품 소개는 고른 두 장
  assert.ok(feed.every((post) => post.productName === '자연산 도미' && !Number.isNaN(Date.parse(post.createdAt))))
  assert.notEqual(feed[0].id, feed[1].id)
  assert.deepEqual(loadFeed(), feed) // 저장한 것을 그대로 다시 불러온다
})

test('게시: 활용 예시 사진이 여러 장이면 만든 사진만 모두 넣는다', async () => {
  const [usage] = await publishPosts(sampleResult({
    usageImages: [
      { usage: '구이', image_url: PHOTO },
      { usage: '찜', image_url: null, error: '활용 예시 사진을 만들지 못했습니다.' },
      { usage: '탕', image_url: PHOTO },
    ],
  }))
  assert.equal(usage.kind, 'usage')
  assert.deepEqual(usage.images, [PHOTO, PHOTO])
})

test('게시: 인스타그램 주소가 있으면 저장하고, 없으면 null로 둔다', async () => {
  const withLinks = await publishPosts({ ...sampleResult(), permalinks: { product: 'https://instagram.example/p/1', usage: 'https://instagram.example/p/2' } })
  assert.deepEqual(withLinks.slice(0, 2).map((post) => post.permalink), ['https://instagram.example/p/2', 'https://instagram.example/p/1'])
  const withoutLinks = await publishPosts(sampleResult())
  assert.deepEqual(withoutLinks.slice(0, 2).map((post) => post.permalink), [null, null])
})

test('게시: 문구나 활용 예시 결과가 없어도 빈 값으로 저장한다', async () => {
  const feed = await publishPosts({ productName: '자연산 도미', productImages: [PHOTO], product: null, usage: null })
  assert.deepEqual(feed.map((post) => [post.kind, post.caption, post.hashtags, post.images.length]), [
    ['usage', '', [], 0],
    ['product', '', [], 1],
  ])
})

test('게시: 새 게시글이 앞에 쌓이고 최근 30개까지만 남는다', async () => {
  for (let round = 1; round <= 16; round += 1) await publishPosts(sampleResult({ caption: `${round}번째` }))
  const feed = loadFeed()
  assert.equal(feed.length, 30) // 16번 × 2개 = 32개 중 최근 30개
  assert.equal(feed[0].caption, '활용 16번째')
  assert.equal(feed.at(-1).caption, '제품 2번째') // 가장 오래된 1번째 게시글 2개가 빠졌다
})

test('게시: 저장 공간이 모자라면 오래된 것부터 빼고 저장한다', async () => {
  const first = await publishPosts(sampleResult({ caption: '첫 번째' }))
  const twoPosts = JSON.stringify(first).length
  globalThis.localStorage = fakeStorage({ limit: Math.round(twoPosts * 1.6) }) // 게시글 3개까지만 들어가는 저장소
  localStorage.setItem(KEY, JSON.stringify(first))
  const feed = await publishPosts(sampleResult({ caption: '두 번째' }))
  assert.deepEqual(feed.map((post) => post.caption), ['활용 두 번째', '제품 두 번째', '활용 첫 번째'])
  assert.deepEqual(loadFeed(), feed)
})

test('게시: 저장이 아예 안 되는 브라우저에서도 이번 방문 동안 볼 목록은 돌려준다', async () => {
  globalThis.localStorage = fakeStorage({ limit: 0 })
  const feed = await publishPosts(sampleResult())
  assert.deepEqual(feed.map((post) => post.kind), ['usage', 'product'])
  assert.deepEqual(loadFeed(), [])
})

test('피드 비우기: 저장한 게시글을 모두 지우고 빈 목록을 돌려준다', async () => {
  await publishPosts(sampleResult())
  assert.deepEqual(clearFeed(), [])
  assert.deepEqual(loadFeed(), [])
})
