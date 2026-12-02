import { useEffect, useState } from 'react'
import PostCard from '../../components/PostCard.jsx'
import { USE_SAMPLE } from '../../api/postApi.js'
import { estimateMinutes } from '../../anglePresets.js'
import { MAX_PHOTOS, postProgress } from '../../postProgress.js'
import { formatElapsed } from '../../postForm.js'

// 게시글 만들기 ② 결과 (컴퓨터 화면 모양): 만드는 동안 안내, 게시글 카드 2개, 게시 버튼

// 만드는 중에 이전을 누르면 한 번 묻는다. 서버는 그 게시글을 계속 만들어서, 돌아가 다시 시작하면 그 뒤에서 순서를 기다려야 한다.
function goBack(waiting, onBack) {
  const question = '지금 만들던 게시글을 그만두고 입력 화면으로 갈까요? 서버는 이 게시글을 끝까지 만들어서, 다시 시작하면 그 뒤에서 기다려야 합니다.'
  if (waiting && !window.confirm(question)) return
  onBack()
}

// 만드는 동안 지난 시간과 예상 시간을 1초마다 보여 준다. 오래 걸려도 멈춘 게 아니라는 걸 알 수 있게.
function ElapsedTime({ since, minutes }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return <span className="elapsed">{formatElapsed(now - since)} 지남 · 예상 약 {minutes}분</span>
}

export default function ResultStep({ job, storeName, excluded, onToggle, onBack, publishing, publishError, lockedSlides, onPublish }) {
  const { waiting, ready, product, requested, pendingAngles, chosen, tooMany, statusText } = postProgress(job, excluded)

  return (
    <>
      <h1>{ready ? '게시글 2개를 만들었습니다' : '게시글을 만들고 있습니다'}</h1>
      <p className="lead">
        {ready
          ? '인스타그램에서 게시물을 열었을 때의 모습입니다. 사진을 넘겨 보고, 어색한 사진은 체크를 꺼서 뺀 뒤 게시를 누르세요.'
          : `약 ${estimateMinutes(requested.length, { usagePhoto: job.usage_photo !== false })}분 걸립니다. 다 된 사진부터 아래에 나옵니다. 이 화면을 닫지 말고 기다려 주세요.`}
      </p>
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 결과를 보여줍니다.</p>}

      {waiting && (
        <div className="card status" role="status">
          <span className="spinner" aria-hidden="true" />
          <span className="status-text">
            {statusText}
            {job.startedAt && (
              <ElapsedTime since={job.startedAt} minutes={estimateMinutes(requested.length, { usagePhoto: job.usage_photo !== false })} />
            )}
          </span>
        </div>
      )}

      {job.status === 'failed' && (
        <div className="card status error" role="alert">
          {job.message || '게시글을 만들지 못했습니다. 다시 시도해 주세요.'}
        </div>
      )}

      {product && (
        <PostCard
          kind="product"
          storeName={storeName}
          result={product}
          pendingAngles={waiting ? pendingAngles : []}
          excluded={excluded}
          locked={lockedSlides}
          onToggle={onToggle}
        />
      )}
      {job.usage_example && <PostCard kind="usage" storeName={storeName} result={job.usage_example} />}

      {ready && (
        <div className="card">
          <label className="field-label" htmlFor="revise">수정 요청</label>
          <div className="row">
            <input id="revise" type="text" placeholder="배경을 더 밝게, 문구는 짧게" disabled />
            <button type="button" className="secondary" disabled>반영</button>
          </div>
          <p className="hint">게시글에 함께 반영됩니다. 하나만 고치려면 그 게시글의 버튼을 쓰세요. (기능 연결 전)</p>
        </div>
      )}

      {ready && (
        <p className="hint">
          게시를 누르면 팀 시연용 인스타그램 계정에 올라갑니다. 제품 소개는 대표 사진과 체크한 각도 사진이 옆으로 넘겨 보는 게시글 하나로 올라갑니다
          {chosen.length > 1 && ` (${chosen.length}장)`}. 인스타그램은 모든 사진을 첫 장 비율에 맞춰 자릅니다.
          {USE_SAMPLE && ' (예시 결과에서는 실제로 올리지 않습니다.)'}
        </p>
      )}
      {publishError && <div className="card status error" role="alert">{publishError}</div>}
      {ready && chosen.length === 0 && (
        <p className="error">제품 소개 사진을 한 장 이상 넣어야 게시할 수 있습니다.</p>
      )}
      {ready && tooMany && (
        <p className="error">인스타그램에는 게시글 하나에 사진을 {MAX_PHOTOS}장까지 올릴 수 있습니다. 지금 {chosen.length}장이라 각도 사진 체크를 {chosen.length - MAX_PHOTOS}개 꺼 주세요.</p>
      )}
      <div className="footer">
        {/* 올리는 중에는 이전으로 못 가게 한다: 끝나는 순간 완료 화면이 새 입력을 덮던 문제 */}
        <button type="button" className="secondary" disabled={publishing} onClick={() => goBack(waiting, onBack)}>이전</button>
        <button type="button" className="primary" disabled={!ready || chosen.length === 0 || tooMany || publishing} onClick={onPublish}>
          {publishing ? '인스타그램에 올리는 중…' : publishError ? '다시 게시' : '게시'}
        </button>
      </div>
    </>
  )
}
