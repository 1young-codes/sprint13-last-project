import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cleanBios, LOGO_STYLES, logoFileName, logoLines, logoStyle, readBios, sampleStoreBios } from './storeProfile.js'

test('로고 글자: 4자 이하는 한 줄, 두 낱말은 낱말마다 한 줄', () => {
  assert.deepEqual(logoLines('바다수산'), ['바다수산'])
  assert.deepEqual(logoLines('  빵  '), ['빵'])
  assert.deepEqual(logoLines('바다수산 본점'), ['바다수산', '본점'])
})

test('로고 글자: 8자 이하는 반으로 나누고, 더 길면 앞 두 글자만 쓴다', () => {
  assert.deepEqual(logoLines('우리동네빵집'), ['우리동', '네빵집'])
  assert.deepEqual(logoLines('매일 아침 굽는 빵'), ['매일아침', '굽는빵']) // 세 낱말 이상은 붙여서 나눈다
  assert.deepEqual(logoLines('바다수산 본점 가게이름이 아주 길 때'), ['바다'])
  assert.deepEqual(logoLines('가나다라마바사 아자차카타파하'), ['가나']) // 낱말 하나가 6자를 넘으면 줄로 쓰지 않는다
})

test('로고 글자: 빈 이름은 글자 없이, 이모지는 한 글자로 센다', () => {
  assert.deepEqual(logoLines(''), [])
  assert.deepEqual(logoLines('   '), [])
  assert.deepEqual(logoLines(undefined), [])
  assert.deepEqual(logoLines('🍞빵집🍞'), ['🍞빵집🍞'])
})

test('로고 모양: 저장된 이름으로 찾고, 모르는 이름이나 빈 값이면 첫 번째 모양', () => {
  assert.equal(logoStyle('green').id, 'green')
  assert.equal(logoStyle('').id, LOGO_STYLES[0].id)
  assert.equal(logoStyle('없는모양').id, LOGO_STYLES[0].id)
  assert.equal(new Set(LOGO_STYLES.map((style) => style.id)).size, LOGO_STYLES.length) // 이름이 겹치지 않는다
})

test('로고 파일 이름: 빈칸과 파일 이름에 못 쓰는 글자는 밑줄로 바꾼다', () => {
  assert.equal(logoFileName('바다수산'), '바다수산_logo.png')
  assert.equal(logoFileName(' 바다 수산/본점 '), '바다_수산_본점_logo.png')
  assert.equal(logoFileName(''), 'store_logo.png')
})

test('소개글 정리: 빈칸을 한 칸으로, 150자 넘는 것과 겹치는 것은 빼고, 3개까지', () => {
  const exact = '가'.repeat(150)
  assert.deepEqual(
    cleanBios(['  매일 새벽\n들여옵니다 ', '가'.repeat(151), exact, '매일 새벽 들여옵니다', '', 7, '셋째', '넷째']),
    ['매일 새벽 들여옵니다', exact, '셋째'],
  )
  assert.deepEqual(cleanBios(undefined), [])
  assert.deepEqual(cleanBios('글'), [])
})

test('소개글 응답: bios 목록을 읽고, 모양이 다르면 빈 목록', () => {
  assert.deepEqual(readBios({ bios: ['소개 하나', '소개 둘'] }), ['소개 하나', '소개 둘'])
  assert.deepEqual(readBios({}), [])
  assert.deepEqual(readBios(null), [])
  assert.deepEqual(readBios({ bios: '소개' }), [])
})

test('예시 소개글: 입력한 가게 이름, 업종, 직접 쓴 소개만 쓰고 가게 이름이 없으면 만들지 않는다', () => {
  const bios = sampleStoreBios({ name: ' 바다수산 ', category: '수산물 가게', bio: '영업 9시~20시' })
  assert.equal(bios.length, 3)
  assert.ok(bios.every((bio) => bio.includes('바다수산') && bio.length <= 150))
  assert.ok(bios.some((bio) => bio.includes('수산물 가게')))
  assert.ok(bios.some((bio) => bio.includes('영업 9시~20시')))
  assert.equal(sampleStoreBios({ name: '바다수산' }).length, 3) // 업종과 소개가 없어도 후보는 나온다
  assert.deepEqual(sampleStoreBios({ name: '  ' }), [])
  assert.deepEqual(sampleStoreBios(), [])
})
