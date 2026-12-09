// 광고 만들기와 광고 고치기(후수정, #74)에서 서버 응답을 화면에 보여 줄 값으로 바꾼다. 화면 모양과 서버 연결은 들어 있지 않다.
// 주소와 값은 docs/api-spec.md의 "광고 후수정"을 따른다.

export const MAX_REQUEST = 200 // 서버가 받는 수정 요청 글자 수

// 사장님께 보여 줄 안내 문장
export const NEED_DETAIL = '조금 더 구체적으로 적어 주세요. 예: "제목 더 크게", "배경은 바다로"'
export const NOTHING_TO_EDIT = '고칠 내용을 찾지 못했습니다. 다시 적어 주세요.'

// POST /ads/{ad_id}/edit 응답(수정 계획)을 화면 값으로 바꾼다.
//   planId: 실행할 때 쓸 번호
//   steps: [{ label, summary, layer }] 화면은 label과 summary만 보여 준다 (문서)
//   needsDetail: 서버가 되물었다(clarify). 보기 고르는 화면은 나중에 하고, 지금은 다시 적게 한다 (원영님 12/9)
//   empty: 고칠 내용을 못 찾았다
//   hasImageStep: 사진을 고치는 수정이 있다. 몇 분 걸리므로 미리 알린다
export function readPlan(body) {
  const steps = (Array.isArray(body?.steps) ? body.steps : [])
    .filter((step) => step && typeof step.summary === 'string')
    .map((step) => ({ label: step.label ?? '', summary: step.summary, layer: step.layer === 'image' ? 'image' : 'text' }))
  const needsDetail = Array.isArray(body?.clarify) && body.clarify.length > 0
  return {
    planId: typeof body?.plan_id === 'string' ? body.plan_id : null,
    steps,
    needsDetail,
    empty: !needsDetail && steps.length === 0,
    hasImageStep: steps.some((step) => step.layer === 'image'),
  }
}

// 광고를 만들거나 고치는 작업 상태(status, queue_position)를 안내 문장으로 바꾼다.
//   kind: 'create'(광고 만들기) 또는 'edit'(고치기)
export function adProgressText(job, kind = 'edit') {
  if (job?.status === 'queued') {
    return job.queue_position > 0 ? `순서를 기다리는 중입니다 (앞에 ${job.queue_position}개)` : '순서를 기다리는 중입니다'
  }
  return kind === 'create' ? '광고를 만드는 중입니다' : '광고를 고치는 중입니다'
}

// 작업이 끝났는지 (더 묻지 않아도 되는지)
export function isFinished(job) {
  return job?.status === 'done' || job?.status === 'failed'
}
