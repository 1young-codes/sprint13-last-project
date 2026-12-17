import { postSlides } from './postSlides.js'
import { formatDuration, usagePhotoSeconds } from './anglePresets.js'

// 서버가 돌려준 작업 상태(job)를 화면에 보여 줄 값으로 바꾼다. 화면 모양은 들어 있지 않다.
// 컴퓨터 화면과 휴대폰 화면이 같이 쓴다.
//   excluded: 결과에서 체크를 꺼서 뺀 사진 key 목록
// 서버 단계(stage)별 안내 문장. angles는 진행 숫자를 붙여서 따로 만든다.
// 인스타그램이 게시글 하나에 받는 사진 수 (대표 사진 포함, 서버 MAX_PHOTOS와 같다)
export const MAX_PHOTOS = 10

const STAGE_TEXT = {
  retouch: '대표 사진을 보정하는 중입니다',
  angles: '각도 사진을 만드는 중입니다',
  usage_photo: '활용 예시 사진을 만드는 중입니다 (' + formatDuration(usagePhotoSeconds()) + ')',
  texts: '문구와 해시태그를 만드는 중입니다',
}

export function postProgress(job, excluded = []) {
  const waiting = job.status === 'queued' || job.status === 'running'
  const ready = job.status === 'ready'
  const product = job.product_photo
  const requested = job.angles ?? []
  const finished = product?.angle_images?.length ?? 0
  const pendingAngles = requested.slice(finished) // 아직 만드는 중인 각도
  // 게시할 제품 소개 사진: 다 만들어졌고 체크를 끄지 않은 것
  const chosen = product ? postSlides(product).filter((slide) => slide.url && !excluded.includes(slide.key)) : []
  // 게시할 때 서버에 보낼 각도 이름. 서버가 대표 사진을 첫 장에 두고 이 각도 사진을 뒤에 붙인다(원영님 #51)
  const publishAngles = chosen.filter((slide) => slide.key !== 'original').map((slide) => slide.key)
  const tooMany = chosen.length > MAX_PHOTOS

  // 서버가 지금 하는 단계(stage, #38)가 오면 그것으로 알린다. 예전 서버처럼 없으면 받은 결과로 짐작한다.
  const angleText = `각도 사진을 만드는 중입니다 (${finished}\u00a0/\u00a0${requested.length})` // 숫자가 함께 줄바꿈되게 \u00a0
  let statusText = '사진과 문구를 만드는 중입니다'
  if (job.status === 'queued') {
    statusText = job.queue_position > 0 ? `순서를 기다리는 중입니다 (앞에 ${job.queue_position}개)` : '순서를 기다리는 중입니다'
  } else if (job.stage === 'usage_photo' && job.usageCount > 1) {
    // 활용 예시를 여러 개 고르면 장 수와 늘어난 시간을 알린다
    statusText = `활용 예시 사진 ${job.usageCount}장을 만드는 중입니다 (${formatDuration(usagePhotoSeconds(job.usageCount))})`
  } else if (job.stage && STAGE_TEXT[job.stage]) {
    statusText = job.stage === 'angles' ? angleText : STAGE_TEXT[job.stage]
  } else if (product && pendingAngles.length > 0) {
    statusText = angleText
  } else if (product) {
    statusText = job.usage_photo === false ? STAGE_TEXT.texts : '활용 예시 사진과 문구를 만드는 중입니다'
  }

  return { waiting, ready, product, requested, finished, pendingAngles, chosen, publishAngles, tooMany, statusText }
}
