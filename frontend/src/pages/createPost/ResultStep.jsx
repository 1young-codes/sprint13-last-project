import { useEffect, useState } from 'react'
import PostCard from '../../components/PostCard.jsx'
import { USE_SAMPLE } from '../../api/postApi.js'
import { estimateMinutes, formatDuration, redoSeconds } from '../../anglePresets.js'
import { MAX_PHOTOS, postProgress } from '../../postProgress.js'
import { usageSlides } from '../../postSlides.js'
import { formatElapsed } from '../../postForm.js'

// 게시글 만들기 ② 결과 (컴퓨터 화면 모양): 만드는 동안 안내, 게시글 카드 2개, 게시 버튼

// 만드는 중에 이전을 누르면 한 번 묻는다. 그러면 서버에 그만두라고 알리고 입력 화면으로 간다 (AD-95).
function goBack(waiting, onBack) {
  const question = '만들던 게시글을 그만두고 입력 화면으로 갈까요? 입력한 내용은 그대로 남습니다.'
  if (waiting && !window.confirm(question)) return
  onBack()
}

// 만드는 동안 지난 시간과 예상 시간을 1초마다 보여 준다. 오래 걸려도 멈춘 게 아니라는 걸 알 수 있게.
function ElapsedTime({ since, estimate }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return <span className="elapsed">{formatElapsed(now - since)} 지남 · 예상 {estimate}</span>
}

// 다시 만드는 동안 보여 줄 문장
function redoText(redoing) {
  if (redoing.kind === 'revise') return '수정 요청을 두 게시글 문구에 반영하는 중입니다'
  if (redoing.kind === 'caption') return `${redoing.post === 'usage_example' ? '활용 예시' : '제품 소개'} 문구와 해시태그를 다시 쓰는 중입니다`
  if (redoing.post === 'usage_example') {
    return `활용 예시${redoing.angle ? ` '${redoing.angle}'` : ''} 사진을 다시 만드는 중입니다`
  }
  return '각도 사진을 다시 만드는 중입니다'
}

export default function ResultStep({
  job,
  storeName,
  excluded,
  onToggle,
  onBack,
  publishing,
  publishError,
  lockedSlides,
  onPublish,
  redoing,
  redoError,
  onRedoPhoto,
  onRewrite,
  onRevise,
}) {
  const { waiting, ready, product, requested, pendingAngles, chosen, tooMany, statusText } = postProgress(job, excluded)
  const [revise, setRevise] = useState('')
  const canRedo = ready && !publishing
  const estimate = redoing
    ? formatDuration(redoSeconds(redoing))
    : `약 ${estimateMinutes(requested.length, { usagePhoto: job.usage_photo !== false, usageCount: job.usageCount })}분`
  const captionRedo = (post) => Boolean(redoing && (redoing.kind === 'revise' || (redoing.kind === 'caption' && redoing.post === post)))
  const photoRedo = (post) => (redoing?.kind === 'photo' && redoing.post === post ? (redoing.angle ?? 'usage') : null)

  function submitRevise(event) {
    event.preventDefault()
    if (!revise.trim()) return
    onRevise(revise.trim())
    setRevise('')
  }

  return (
    <>
      {waiting || ready ? (
        <>
          <h1>{ready ? '게시글 2개를 만들었습니다' : redoing ? '고친 부분을 다시 만들고 있습니다' : '게시글을 만들고 있습니다'}</h1>
          <p className="lead">
            {ready
              ? '인스타그램에서 게시물을 열었을 때의 모습입니다. 사진을 넘겨 보고, 어색한 사진은 체크를 꺼서 빼거나 다시 만든 뒤 게시를 누르세요.'
              : redoing
                ? `${estimate} 걸립니다. 고친 부분만 다시 만들고 나머지는 그대로 둡니다.`
                : `${estimate} 걸립니다. 다 된 사진부터 아래에 나옵니다. 다른 탭에 다녀와도 이어서 볼 수 있어요. 새로고침은 피해주세요.`}
          </p>
        </>
      ) : <h1>{job.status === 'cancelled' ? '게시글 만들기를 취소했습니다' : '게시글을 만들지 못했습니다'}</h1>}
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 결과를 보여줍니다.</p>}

      {waiting && (
        <div className="card status" role="status">
          <span className="spinner" aria-hidden="true" />
          <span className="status-text">
            {redoing && job.status !== 'queued' ? redoText(redoing) : statusText}
            {job.startedAt && <ElapsedTime since={job.startedAt} estimate={estimate} />}
          </span>
        </div>
      )}

      {/* 서버가 다시 만들기를 받지 않았거나(redoError), 다시 만들다 실패했을 때(job.redo_error). 이전 결과는 그대로 있다 */}
      {(redoError || (!waiting && job.redo_error)) && (
        <div className="card status error" role="alert">{redoError || job.redo_error}</div>
      )}

      {job.status === 'cancelled' && (
        <div className="card status error" role="alert">{job.message || '그만둔 작업입니다. 이전을 눌러 다시 시작해 주세요.'}</div>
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
          canRedo={canRedo}
          onRedoPhoto={onRedoPhoto}
          onRewrite={(request) => onRewrite('product_photo', request)}
          redoingKey={photoRedo('product_photo')}
          redoingCaption={captionRedo('product_photo')}
        />
      )}
      {job.usage_example && (
        <PostCard
          kind="usage"
          storeName={storeName}
          result={job.usage_example}
          canRedo={canRedo}
          locked={usageSlides(job.usage_example).map((slide) => slide.key)}
          canRedoPhoto={job.usage_photo !== false}
          onRedoPhoto={(key) => onRedoPhoto(key, 'usage_example')}
          onRewrite={(request) => onRewrite('usage_example', request)}
          redoingKey={photoRedo('usage_example')}
          redoingCaption={captionRedo('usage_example')}
        />
      )}

      {(ready || redoing) && (
        <form className="card" onSubmit={submitRevise}>
          <label className="field-label" htmlFor="revise">수정 요청</label>
          <div className="row">
            <input
              id="revise"
              type="text"
              placeholder="예: 문구는 짧게, 더 친근하게"
              value={revise}
              disabled={!canRedo}
              onChange={(event) => setRevise(event.target.value)}
            />
            <button type="submit" className="secondary" disabled={!canRedo || !revise.trim()}>반영</button>
          </div>
          <p className="hint">두 게시글 문구에 함께 반영됩니다(지금은 문구만, 약 15초). 하나만 고치려면 그 게시글의 "문구 고치기"를 쓰세요.</p>
        </form>
      )}

      {ready && (
        <p className="hint">
          게시를 누르면 팀 시연용 인스타그램 계정에 올라갑니다. 제품 소개는 대표 사진과 체크한 각도 사진이 옆으로 넘겨 보는 게시글 하나로 올라갑니다
          {chosen.length > 1 && ` (${chosen.length}장)`}. 활용 예시는 만든 사진이 모두 한 게시글로 올라갑니다.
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
