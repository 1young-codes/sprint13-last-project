import { test } from 'node:test'
import assert from 'node:assert/strict'
import { adProgressText, isFinished, readPlan } from './adEdit.js'

// 문서(docs/api-spec.md "광고 후수정")의 수정 계획 예시
const planned = {
  plan_id: '3f9a1c2b7d10',
  status: 'planned',
  steps: [
    { branch: 'image_background', label: '배경', layer: 'image', summary: '배경을 바닷가로 바꿉니다', arguments: {} },
    { branch: 'text_size', label: '글자 크기', layer: 'text', summary: '제목을 1.3배로 키웁니다', arguments: {} },
  ],
  clarify: [],
}

test('수정 계획에서 화면에 보일 이름과 설명만 꺼낸다', () => {
  const plan = readPlan(planned)
  assert.equal(plan.planId, '3f9a1c2b7d10')
  assert.deepEqual(plan.steps.map((step) => step.summary), ['배경을 바닷가로 바꿉니다', '제목을 1.3배로 키웁니다'])
  assert.equal(plan.hasImageStep, true)
  assert.equal(plan.needsDetail, false)
  assert.equal(plan.empty, false)
})

test('서버가 되물으면 다시 적게 하고, 고칠 것이 없으면 빈 계획으로 본다', () => {
  const asked = readPlan({ ...planned, steps: [], clarify: [{ question: '어떤 부분을 바꿀까요?', choices: [] }] })
  assert.equal(asked.needsDetail, true)
  assert.equal(asked.empty, false)
  const nothing = readPlan({ ...planned, steps: [] })
  assert.equal(nothing.empty, true)
  assert.equal(readPlan(null).empty, true)
})

test('글자만 고치면 사진 수정 안내를 하지 않는다', () => {
  assert.equal(readPlan({ ...planned, steps: [planned.steps[1]] }).hasImageStep, false)
})

test('대기 순서와 진행 문장', () => {
  assert.equal(adProgressText({ status: 'queued', queue_position: 2 }), '순서를 기다리는 중입니다 (앞에 2개)')
  assert.equal(adProgressText({ status: 'queued', queue_position: null }), '순서를 기다리는 중입니다')
  assert.equal(adProgressText({ status: 'running' }, 'create'), '광고를 만드는 중입니다')
  assert.equal(adProgressText({ status: 'running' }, 'edit'), '광고를 고치는 중입니다')
  assert.equal(isFinished({ status: 'done' }), true)
  assert.equal(isFinished({ status: 'running' }), false)
})
