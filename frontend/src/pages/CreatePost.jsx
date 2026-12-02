import { useEffect, useState } from 'react'
import Stepper from '../components/Stepper.jsx'
import PhotoDrop from '../components/PhotoDrop.jsx'
import PostCard from '../components/PostCard.jsx'
import AnglePicker from '../components/AnglePicker.jsx'
import { FeedGrid, ProfileHead } from '../components/Feed.jsx'
import { USE_SAMPLE } from '../api/postApi.js'
import { estimateMinutes, formatDuration, redoSeconds } from '../anglePresets.js'
import { useCreatePost } from '../hooks/useCreatePost.js'
import { postProgress } from '../postProgress.js'
import { formatElapsed, usageItems } from '../postForm.js'

// 게시글 만들기 (매번): ① 입력 → ② 결과 → ③ 게시
// 이 파일은 컴퓨터 화면의 "모양"만 맡는다. 입력 검사, 상태 묻기, 사진 빼기 같은 동작은
// hooks/useCreatePost.js에 있어서, 휴대폰 전용 화면을 만들어도 그대로 쓸 수 있다.
//   storeName: 게시글 위쪽과 가게 프로필에 나오는 이름 (가게 설정에서 넣는다)
//   storeBio: 가게 프로필의 한 줄 소개, feed: 게시한 게시글 목록, onPublished(feed): 게시해서 피드가 바뀌었을 때, onGoTo(tab): 다른 탭으로
export default function CreatePost({ storeName, storeBio, feed = [], onPublished, onGoTo }) {
  const {
    step,
    photoUrl,
    changePhoto,
    form,
    setField,
    suggestions,
    suggesting,
    pickSuggestion,
    angles,
    setAngles,
    priceError,
    missing,
    canStart,
    submitting,
    submitError,
    start,
    job,
    excluded,
    toggleSlide,
    backToInput,
    publishing,
    publishError,
    publish,
    lockedSlides,
    published,
    redoing,
    redoError,
    redoPhoto,
    rewriteCaption,
    reviseCaptions,
    restart,
  } = useCreatePost({ onPublished })

  return (
    <section className="page">
      <Stepper steps={['입력', '결과', '게시']} current={step} />

      {step === 0 && (
        <>
          <h1>오늘 올릴 제품을 알려주세요</h1>
          <p className="lead">사진 한 장과 상품 정보를 넣으면 게시글 2개를 만듭니다. 하나는 제품 소개, 하나는 활용 예시입니다.</p>
          <div className="card form">
            <label className="field-label">제품 사진</label>
            <PhotoDrop previewUrl={photoUrl} onChange={changePhoto} />

            <div className="fields">
              <div className="field">
                <label className="field-label" htmlFor="productName">품목</label>
                <input
                  id="productName"
                  type="text"
                  placeholder="예: 자연산 도미"
                  value={form.productName}
                  onChange={(event) => setField('productName', event.target.value)}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="unit">단위</label>
                <input
                  id="unit"
                  type="text"
                  placeholder="예: 1마리, kg, 500g"
                  value={form.unit}
                  onChange={(event) => setField('unit', event.target.value)}
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="price">가격 (원)</label>
                <input
                  id="price"
                  type="text"
                  inputMode="numeric"
                  placeholder="예: 25000"
                  value={form.price}
                  aria-invalid={priceError}
                  onChange={(event) => setField('price', event.target.value)}
                />
                {priceError && <p className="error">숫자로만 적어주세요. 예: 25000</p>}
              </div>
            </div>

            <label className="field-label" htmlFor="usageExample">활용 예시</label>
            <textarea
              id="usageExample"
              rows={2}
              placeholder="예: 회로 먹거나, 소금구이, 맑은 탕으로 끓이기"
              value={form.usageExample}
              onChange={(event) => setField('usageExample', event.target.value)}
            />
            <UsageSuggestions
              suggestions={suggestions}
              suggesting={suggesting}
              picked={usageItems(form.usageExample)}
              onPick={pickSuggestion}
            />
            <p className="hint">손님이 이 상품을 어떻게 먹거나 쓰면 좋은지 적어주세요. 활용 예시 게시글에 쓰입니다.</p>

            <label className="field-label" htmlFor="notes">기타 <span className="optional">(선택)</span></label>
            <textarea
              id="notes"
              rows={2}
              placeholder="예: 오늘 아침 직접 받아온 것, '무첨가' 같은 표현은 빼주세요"
              value={form.notes}
              onChange={(event) => setField('notes', event.target.value)}
            />
            <p className="hint">강조하고 싶은 점이나 넣지 말았으면 하는 표현을 자유롭게 적어주세요.</p>

            <AnglePicker selected={angles} onChange={setAngles} />
          </div>
          {submitError && <div className="card status error" role="alert">{submitError}</div>}
          <div className="footer">
            <span className="hint">
              {canStart ? `다음을 누르면 게시글을 만들기 시작합니다. 약 ${estimateMinutes(angles.length)}분 걸립니다.` : `아직 안 넣은 칸: ${missing.join(', ')}`}
            </span>
            <button type="button" className="primary" disabled={!canStart || submitting} onClick={start}>
              {submitting ? '보내는 중…' : '다음'}
            </button>
          </div>
        </>
      )}

      {step === 1 && (
        <ResultStep
          job={job}
          storeName={storeName}
          excluded={excluded}
          onToggle={toggleSlide}
          onBack={backToInput}
          publishing={publishing}
          publishError={publishError}
          lockedSlides={lockedSlides}
          onPublish={publish}
          redoing={redoing}
          redoError={redoError}
          onRedoPhoto={redoPhoto}
          onRewrite={rewriteCaption}
          onRevise={reviseCaptions}
        />
      )}

      {step === 2 && job?.status === 'ready' && (
        <PublishedStep storeName={storeName} storeBio={storeBio} feed={feed} published={published} onMore={restart} onGoTo={onGoTo} />
      )}
    </section>
  )
}

// 활용 예시 추천 후보. 누르면 칸에 들어가고, 다시 누르면 빠진다. 후보가 없으면 아무것도 보이지 않는다.
// 추천 이유(#44)가 있으면 후보마다 한 줄씩 옆에 보여 주고, 하나도 없으면 예전처럼 버튼만 한 줄로 놓는다.
function UsageSuggestions({ suggestions, suggesting, picked, onPick }) {
  if (suggesting) return <p className="hint suggest">어울리는 활용 예시를 찾는 중입니다…</p>
  if (suggestions.length === 0) return null
  const withReasons = suggestions.some((item) => item.reason)
  const chip = (item) => (
    <button
      key={item.name}
      type="button"
      className={picked.includes(item.name) ? 'chip on' : 'chip'}
      aria-pressed={picked.includes(item.name)}
      onClick={() => onPick(item.name)}
    >
      {picked.includes(item.name) ? '✓ ' : '+ '}
      {item.name}
    </button>
  )
  if (!withReasons) {
    return (
      <div className="suggest">
        <span className="hint">추천</span>
        <div className="chips">{suggestions.map(chip)}</div>
      </div>
    )
  }
  return (
    <div className="suggest reasons">
      <span className="hint">추천 (누르면 칸에 들어갑니다)</span>
      <ul className="suggest-list">
        {suggestions.map((item) => (
          <li key={item.name}>
            {chip(item)}
            {item.reason && <span className="suggest-reason">{item.reason}</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}

// 만드는 중에 이전을 누르면 한 번 묻는다. 서버는 그 게시글을 계속 만들어서, 돌아가 다시 시작하면 그 뒤에서 순서를 기다려야 한다.
function goBack(waiting, onBack) {
  const question = '지금 만들던 게시글을 그만두고 입력 화면으로 갈까요? 서버는 이 게시글을 끝까지 만들어서, 다시 시작하면 그 뒤에서 기다려야 합니다.'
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
  if (redoing.post === 'usage_example') return '활용 예시 사진을 다시 만드는 중입니다 (약 5분)'
  return redoing.angle ? '각도 사진을 다시 만드는 중입니다' : '대표 사진을 다시 만드는 중입니다'
}

function ResultStep({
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
  const { waiting, ready, product, requested, pendingAngles, chosen, statusText } = postProgress(job, excluded)
  const [revise, setRevise] = useState('')
  const canRedo = ready && !publishing
  const estimate = redoing
    ? formatDuration(redoSeconds(redoing))
    : `약 ${estimateMinutes(requested.length, { usagePhoto: job.usage_photo !== false })}분`
  const captionRedo = (post) => Boolean(redoing && (redoing.kind === 'revise' || (redoing.kind === 'caption' && redoing.post === post)))
  const photoRedo = (post) => (redoing?.kind === 'photo' && redoing.post === post ? (redoing.angle ?? 'original') : null)

  function submitRevise(event) {
    event.preventDefault()
    if (!revise.trim()) return
    onRevise(revise.trim())
    setRevise('')
  }

  return (
    <>
      <h1>{ready ? '게시글 2개를 만들었습니다' : redoing ? '고친 부분을 다시 만들고 있습니다' : '게시글을 만들고 있습니다'}</h1>
      <p className="lead">
        {ready
          ? '인스타그램에서 게시물을 열었을 때의 모습입니다. 사진을 넘겨 보고, 어색한 사진은 체크를 꺼서 빼거나 다시 만든 뒤 게시를 누르세요.'
          : redoing
            ? `${estimate} 걸립니다. 고친 부분만 다시 만들고 나머지는 그대로 둡니다.`
            : `${estimate} 걸립니다. 다 된 사진부터 아래에 나옵니다. 이 화면을 닫지 말고 기다려 주세요.`}
      </p>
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
          canRedoPhoto={job.usage_photo !== false}
          onRedoPhoto={onRedoPhoto}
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
              placeholder="예: 문구는 짧게, 가격을 앞에"
              value={revise}
              disabled={!canRedo}
              onChange={(event) => setRevise(event.target.value)}
            />
            <button type="submit" className="secondary" disabled={!canRedo || !revise.trim()}>반영</button>
          </div>
          <p className="hint">두 게시글 문구에 함께 반영됩니다(지금은 문구만, 약 10초). 하나만 고치려면 그 게시글의 "문구 고치기"를 쓰세요.</p>
        </form>
      )}

      {ready && (
        <p className="hint">
          게시를 누르면 팀 시연용 인스타그램 계정에 올라갑니다. 지금은 게시글마다 대표 사진 한 장만 올라가고, 고른 각도 사진은 내 피드에만 보입니다.
          {USE_SAMPLE && ' (예시 결과에서는 실제로 올리지 않습니다.)'}
        </p>
      )}
      {publishError && <div className="card status error" role="alert">{publishError}</div>}
      {ready && chosen.length === 0 && (
        <p className="error">제품 소개 사진을 한 장 이상 넣어야 게시할 수 있습니다.</p>
      )}
      <div className="footer">
        {/* 올리는 중에는 이전으로 못 가게 한다: 끝나는 순간 완료 화면이 새 입력을 덮던 문제 */}
        <button type="button" className="secondary" disabled={publishing} onClick={() => goBack(waiting, onBack)}>이전</button>
        <button type="button" className="primary" disabled={!ready || chosen.length === 0 || publishing} onClick={onPublish}>
          {publishing ? '인스타그램에 올리는 중…' : publishError ? '다시 게시' : '게시'}
        </button>
      </div>
    </>
  )
}

// 게시 뒤: 방금 올린 2개에 "새 게시물" 표시, 그 뒤에 예전 게시글이 이어진다 (최대 4개 더)
const PREVIOUS_SHOWN = 4

function PublishedStep({ storeName, storeBio, feed, published, onMore, onGoTo }) {
  const shown = feed.slice(0, 2 + PREVIOUS_SHOWN)
  const product = published?.product
  const usage = published?.usage
  const count = [product, usage].filter((item) => item?.ok).length
  const link = product?.permalink || (usage?.ok && usage.permalink) || null

  return (
    <>
      <div className="card done-banner" role="status">
        <strong>✓ 인스타그램에 게시글 {count}개를 올렸습니다{USE_SAMPLE ? ' (예시)' : ''}</strong>
        <span>아래는 손님이 가게 프로필에 들어왔을 때 보게 될 모습입니다. 내 피드에는 2개 모두 저장했습니다.</span>
      </div>
      {usage && !usage.ok && (
        <p className={usage.skipped ? 'hint' : 'error'}>{usage.skipped ? usage.message : `활용 예시는 올리지 못했습니다. ${usage.message}`}</p>
      )}

      <div className="card profile">
        <ProfileHead storeName={storeName} bio={storeBio} count={feed.length} />
        <FeedGrid
          posts={shown}
          newCount={2}
          tail={
            feed.length > shown.length ? (
              <button type="button" className="tile empty tile-button" onClick={() => onGoTo?.('feed')}>
                내 피드에서 {feed.length - shown.length}개 더 보기
              </button>
            ) : (
              <div className="tile empty">다음 게시글이 여기에 쌓입니다</div>
            )
          }
        />
      </div>

      <div className="footer end">
        {/* 올라갔지만 게시물 주소를 못 받으면 링크를 숨긴다 (원영님 안내) */}
        {link && (
          <a className="button secondary" href={link} target="_blank" rel="noreferrer">
            인스타그램에서 확인하기
          </a>
        )}
        <button type="button" className="secondary" onClick={() => onGoTo?.('feed')}>내 피드 보기</button>
        <button type="button" className="primary" onClick={onMore}>게시글 더 만들기</button>
      </div>
    </>
  )
}
