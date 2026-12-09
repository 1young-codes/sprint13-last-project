import { useEffect, useState } from 'react'
import { USE_SAMPLE } from '../../api/postApi.js'
import { MAX_REQUEST, adProgressText } from '../../adEdit.js'
import { formatElapsed } from '../../postForm.js'
import { useAdStudio } from '../../hooks/useAdStudio.js'

// 광고 화면 (#74 광고 후수정): 내 피드 게시글로 광고를 만들고, 사장님 말로 고친다.
// 동작은 hooks/useAdStudio.js가 맡고, 이 파일은 모양만 맡는다. 컴퓨터는 왼쪽 광고·오른쪽 고치기, 휴대폰은 위아래로 놓인다.
//   post: 광고를 만들 내 피드 게시글, onClose(): 내 피드로 돌아가기

function Elapsed({ since }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return <span className="elapsed">{formatElapsed(now - since)} 지남</span>
}

export default function AdStudio({ post, onClose }) {
  const studio = useAdStudio({ post })
  const { phase, ad, job, request, changeRequest, plan, notice, error, notes, sendRequest, applyPlan, rewrite } = studio
  const working = phase === 'creating' || phase === 'applying'

  function back() {
    if (working && !window.confirm('광고 작업이 끝나지 않았습니다. 내 피드로 돌아갈까요? 작업은 서버에서 계속됩니다.')) return
    onClose()
  }

  function submit(event) {
    event.preventDefault()
    sendRequest()
  }

  return (
    <section className="ad-studio">
      <div className="ad-head">
        <button type="button" className="link" onClick={back}>← 내 피드로</button>
        <h2>{post.productName} 광고</h2>
      </div>
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 광고를 보여줍니다.</p>}

      <div className="ad-layout">
        <div className="card ad-picture">
          {ad?.imageUrl ? (
            <img src={ad.imageUrl} alt={`${post.productName} 광고`} />
          ) : (
            <span className="ad-empty">{phase === 'failed' ? '광고 없음' : '광고를 만드는 중'}</span>
          )}
        </div>

        <div className="ad-panel">
          {working && job && (
            <div className="card status" role="status">
              <span className="spinner" aria-hidden="true" />
              <span className="status-text">
                {adProgressText(job, job.kind)}
                {job.startedAt && <Elapsed since={job.startedAt} />}
                {phase === 'applying' && plan?.hasImageStep && <span className="elapsed">사진을 고치는 수정은 몇 분 걸릴 수 있어요.</span>}
              </span>
            </div>
          )}

          {error && <div className="card status error" role="alert">{error}</div>}

          {phase === 'failed' && (
            <div className="footer end">
              <button type="button" className="secondary" onClick={onClose}>내 피드로</button>
            </div>
          )}

          {notes.length > 0 && (
            <div className="card ad-notes" role="status">
              {notes.map((note) => <p key={note}>{note}</p>)}
            </div>
          )}

          {phase === 'confirm' && plan && (
            <div className="card ad-plan">
              <strong>이렇게 고칠게요</strong>
              <ul>
                {plan.steps.map((step, index) => (
                  <li key={`${step.label}-${index}`}>
                    <span className={`badge ${step.layer}`}>{step.layer === 'image' ? '사진' : '글자'}</span> {step.summary}
                  </li>
                ))}
              </ul>
              {plan.hasImageStep && <p className="hint">사진을 고치는 수정이 있어 몇 분 걸릴 수 있어요.</p>}
              <div className="row">
                <button type="button" className="secondary" onClick={rewrite}>다시 적기</button>
                <button type="button" className="primary" onClick={applyPlan}>이대로 고치기</button>
              </div>
            </div>
          )}

          {(phase === 'ready' || phase === 'planning') && ad && (
            <form className="card ad-request" onSubmit={submit}>
              <label className="field-label" htmlFor="adRequest">어떻게 고칠까요?</label>
              <textarea
                id="adRequest"
                rows={3}
                maxLength={MAX_REQUEST}
                placeholder="예: 제목 더 크게, 배경은 바다로"
                value={request}
                disabled={phase === 'planning'}
                onChange={(event) => changeRequest(event.target.value)}
              />
              {notice && <p className="ad-notice" role="status">{notice}</p>}
              <div className="row ad-request-foot">
                <span className="hint">{phase === 'planning' ? '요청을 읽는 중이에요 (5~10초)' : `${request.length} / ${MAX_REQUEST}`}</span>
                <button type="submit" className="primary" disabled={!request.trim() || phase === 'planning'}>
                  {phase === 'planning' ? '읽는 중…' : '고치기'}
                </button>
              </div>
            </form>
          )}
        </div>
      </div>
    </section>
  )
}
