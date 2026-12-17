import { useEffect, useState } from 'react'
import { USE_SAMPLE } from '../../api/postApi.js'
import { downloadAd } from '../../api/adApi.js'
import {
  createEstimate,
  designLabel,
  CREATE_FAILED,
  FAST_ESTIMATE,
  MAX_REQUEST,
  SLOW_ESTIMATE,
  createProgressText,
  editProgressText,
  isCreating,
  versionName,
} from '../../adEdit.js'
import { formatElapsed } from '../../postForm.js'
import { useAdStudio } from '../../hooks/useAdStudio.js'
import PortraitStudio from './PortraitStudio.jsx'
import AdList from './AdList.jsx'
import AdForm from './AdForm.jsx'
import AdApproval from './AdApproval.jsx'

// 광고 탭 (#74 광고 후수정, 계약 문서 #80). 목록 → 만들기 칸 → 광고 하나(만드는 중 → 버전·내려받기·말로 고치기).
// 동작은 hooks/useAdStudio.js가 맡고, 이 파일들은 모양만 맡는다. 컴퓨터는 왼쪽 광고·오른쪽 고치기, 휴대폰은 위아래로 놓인다.

function Elapsed({ since }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  return <span className="elapsed">{formatElapsed(Math.max(0, now - since))} 지남</span>
}

export default function AdStudio() {
  const [portrait, setPortrait] = useState(false)
  const studio = { ...useAdStudio(), openPortrait: () => setPortrait(true) }
  if (portrait) return <PortraitStudio close={() => setPortrait(false)} />
  if (studio.view === 'list') return <AdList openPortrait={studio.openPortrait} studio={studio} />
  if (studio.view === 'form') return <AdForm openPortrait={studio.openPortrait} studio={studio} />
  const { ad } = studio
  if (ad?.status === 'awaiting' || (isCreating(ad?.status) && ['slogan', 'lettering'].includes(ad.phase))) {
    return <AdApproval key={ad.ad_id + ':' + ad.revision + ':' + ad.status} studio={studio}
      elapsed={<Elapsed since={studio.createStartedAt} />} />
  }
  return <AdWork studio={studio} />
}

// 광고 하나
const posterStages = [
  ['brief', '확정한 글자에 맞춰 구도 기획'],
  ['scene', '상품 사진과 배경 생성'],
  ['typeset', '제목과 가격 배치'],
  ['review', '완성본 검수와 보정'],
  ['mobile', '휴대폰 화면 확인'],
  ['compose', '최종 시안 저장'],
]

function AdWork({ studio }) {
  const { ad, createStartedAt, cancelCreate, backToForm, showList, versions, revert, edit, error, notes } = studio
  const [saveError, setSaveError] = useState('')
  const productName = ad?.fields?.product_name ?? ''
  const creating = isCreating(ad?.status)
  const ready = ad?.status === 'ready'
  const options = versions?.versions ?? []
  const designs = options.filter((item) => item.candidate)
  const current = options.find((item) => item.id === ad?.current)
  const progress = ad?.progress
  const busy = Boolean(edit) || studio.editPhase !== 'idle'

  async function save() {
    setSaveError('')
    const ext = USE_SAMPLE ? 'jpg' : 'png'
    // 파일 이름은 화면의 버전 이름과 같게 한국어로 쓴다. 예: 참도미-처음광고, 참도미-2번째수정
    const saved = await downloadAd(ad.image_url, `${productName || '광고'}-${(current ? designLabel(current, options) : versionName(ad.current ?? 'original')).replace(/\s/g, '')}.${ext}`)
    if (!saved) setSaveError('광고 사진을 받지 못했습니다. 잠시 뒤 다시 시도해 주세요.')
  }

  return (
    <section className="page ad-studio">
      <div className="ad-head">
        <button type="button" className="link" onClick={showList}>← 광고 목록</button>
        <button type="button" className="secondary" onClick={studio.openPortrait}>인물 포스터 만들기</button>
        <h2>{productName ? `${productName} 광고` : '광고'}</h2>
      </div>
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 광고를 보여줍니다.</p>}

      {ad?.phase === 'poster' && creating && <p className="hint">3 / 3 · 포스터 제작 · 확정한 슬로건 “{ad.headline}”</p>}
      <div className="ad-layout">
        <div className="ad-left">
          <div className="card ad-picture">
            {ad?.image_url ? (
              <img src={ad.image_url} alt={`${productName} 광고`} />
            ) : ad?.status === 'running' && progress && !USE_SAMPLE ? (
              <ol className="poster-stages" aria-label="광고 제작 순서">
                {posterStages.map(([stage, label], index) => (
                  <li key={stage} aria-current={ad.stage === stage ? 'step' : undefined}>
                    <span>{index + 1}</span>
                    {label}
                    {ad.stage === stage && <small>진행 중</small>}
                  </li>
                ))}
              </ol>
            ) : (
              <span className="ad-empty">{creating || !ad ? '광고를 만드는 중' : '광고 없음'}</span>
            )}
          </div>
          {ready && (
            <div className="ad-tools">
              <button type="button" className="secondary" onClick={save} disabled={!ad.image_url}>내려받기</button>
              {saveError && <p className="error">{saveError}</p>}
            </div>
          )}
          {ready && designs.length > 0 && (
            <p className="hint" role="status">
              {versions.requested ? `요청한 ${versions.requested}개 중 ` : ''}시안 {designs.length}개가 검수를 통과했어요.
              {versions.generation_seconds > 0 && ` 생성과 검수에 ${formatElapsed(versions.generation_seconds * 1000)} 걸렸어요.`}
            </p>
          )}
          {ready && options.length > 1 && (
            <div className="ad-versions">
              <span className="field-label">{designs.length ? '시안과 수정 내역' : '버전'}</span>
              <ul>
                {versions.versions.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={item.id === versions.current ? 'ad-version active' : 'ad-version'}
                      aria-current={item.id === versions.current ? 'true' : undefined}
                      disabled={busy}
                      title={item.request || '처음 만든 광고'}
                      onClick={() => revert(item.id)}
                    >
                      <img src={item.image_url} alt="" />
                      <span>{designLabel(item, options)}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="hint">{busy ? '고치는 동안에는 되돌릴 수 없어요.' : '선택한 디자인으로 고치거나 내려받을 수 있어요. 다른 버전도 남아 있어요.'}</p>
            </div>
          )}
        </div>

        <div className="ad-panel">
          {(creating || !ad) && (
            <div className="card status" role="status">
              <span className="spinner" aria-hidden="true" />
              <span className="status-text">
                {creating && progress && !USE_SAMPLE && (
                  <span className="ad-stage">
                    {progress.candidate ? `시안 ${progress.candidate} / ${progress.total}` : `시안 ${progress.total}개 준비 중`}
                    {progress.attempt > 1 && ` · 같은 단계 ${progress.attempt}번째 확인`}
                    {progress.percent > 0 && ` · ${progress.percent}%`}
                    <progress aria-label="광고 생성 진행률" max="100" value={progress.percent} />
                  </span>
                )}
                {ad ? createProgressText(ad) : '광고를 불러오는 중입니다'}
                {progress?.elapsed > 0
                  ? <span className="elapsed">{formatElapsed(progress.elapsed * 1000)} 지남</span>
                  : ad && createStartedAt && <Elapsed since={createStartedAt} />}
                {ad && progress && !USE_SAMPLE && (
                  <span className="elapsed">{createEstimate(progress.total, progress.elapsed)} · 재검수 시 더 걸릴 수 있어요.</span>
                )}
              </span>
              {ad && <button type="button" className="secondary" onClick={cancelCreate}>그만두기</button>}
            </div>
          )}

          {(ad?.status === 'failed' || ad?.status === 'cancelled') && (
            <>
              <div className={ad.status === 'failed' ? 'card status error' : 'card status'} role="alert">
                {ad.message || CREATE_FAILED}
              </div>
              <div className="row">
                <button type="button" className="secondary" onClick={showList}>광고 목록</button>
                <button type="button" className="primary" onClick={backToForm}>다시 만들기</button>
              </div>
            </>
          )}

          {ready && (
            <>
              {error && <div className="card status error" role="alert">{error}</div>}
              {notes.length > 0 && (
                <div className="card ad-notes" role="status">
                  {notes.map((note) => <p key={note}>{note}</p>)}
                </div>
              )}
              {edit && (
                <div className="card status" role="status">
                  <span className="spinner" aria-hidden="true" />
                  <span className="status-text">
                    {editProgressText(edit)}
                    <Elapsed since={edit.startedAt} />
                    {edit.fast !== null && <span className="elapsed">{edit.fast ? FAST_ESTIMATE : SLOW_ESTIMATE}</span>}
                  </span>
                </div>
              )}
              {studio.plan && <PlanCard studio={studio} running={Boolean(edit)} />}
              {!edit && !studio.plan && <RequestForm studio={studio} />}
            </>
          )}
        </div>
      </div>
    </section>
  )
}

// 해석 결과 확인 + 되물음 보기 고르기. running: 이미 고치는 중이면 무엇을 고치는지만 보여 준다
function PlanCard({ studio, running }) {
  const { plan, answers, chooseAnswer, sendAnswers, applyPlan, rewrite, editPhase } = studio
  const asking = plan.clarify.length > 0
  const waiting = editPhase === 'answering' || editPhase === 'starting'

  if (running) {
    return (
      <div className="card ad-plan">
        <strong>이렇게 고치는 중이에요</strong>
        <ul>
          {plan.steps.map((step, index) => (
            <li key={`${step.branch}-${index}`}>
              <span className={`badge ${step.layer}`}>{step.layer === 'image' ? '사진' : '글자'}</span> {step.summary}
            </li>
          ))}
        </ul>
      </div>
    )
  }

  return (
    <div className="card ad-plan">
      {plan.steps.length > 0 && (
        <>
          <strong>{asking ? '이건 이렇게 고칠게요' : '이렇게 고칠게요'}</strong>
          <ul>
            {plan.steps.map((step, index) => (
              <li key={`${step.branch}-${index}`}>
                <span className={`badge ${step.layer}`}>{step.layer === 'image' ? '사진' : '글자'}</span> {step.summary}
              </li>
            ))}
          </ul>
        </>
      )}

      {plan.clarify.map((item, index) => (
        <fieldset key={item.question} className="ad-clarify" disabled={waiting}>
          <legend>{item.question}</legend>
          <div className="chips">
            {item.choices.map((choice) => (
              <button
                key={choice.branch}
                type="button"
                className={answers[index] === choice.branch ? 'chip on' : 'chip'}
                aria-pressed={answers[index] === choice.branch}
                onClick={() => chooseAnswer(index, choice.branch)}
              >
                {choice.label}
              </button>
            ))}
          </div>
        </fieldset>
      ))}

      {!asking && <p className="hint">{plan.fast ? FAST_ESTIMATE : SLOW_ESTIMATE}</p>}
      {asking && <p className="hint">고르기 어려우면 "다시 적기"를 눌러 더 구체적으로 적어 주세요.</p>}
      <div className="row">
        <button type="button" className="secondary" onClick={rewrite} disabled={waiting}>다시 적기</button>
        {asking ? (
          <button type="button" className="primary" onClick={sendAnswers} disabled={waiting || answers.some((value) => !value)}>
            {editPhase === 'answering' ? '읽는 중…' : '골랐어요'}
          </button>
        ) : (
          <button type="button" className="primary" onClick={applyPlan} disabled={waiting}>
            {editPhase === 'starting' ? '시작하는 중…' : '이대로 고치기'}
          </button>
        )}
      </div>
    </div>
  )
}

// 말로 고치기 요청 칸
function RequestForm({ studio }) {
  const { request, changeRequest, sendRequest, editPhase, notice } = studio
  const planning = editPhase === 'planning'

  function submit(event) {
    event.preventDefault()
    sendRequest()
  }

  return (
    <form className="card ad-request" onSubmit={submit}>
      <label className="field-label" htmlFor="adRequest">어떻게 고칠까요?</label>
      <p className="hint">제목을 새로 그리려면 “입체적인 레터링으로 바꿔줘”처럼 요청하세요.</p>
      <textarea
        id="adRequest"
        rows={3}
        maxLength={MAX_REQUEST}
        placeholder="예: 제목 더 크게, 배경은 바다로"
        value={request}
        disabled={planning}
        onChange={(event) => changeRequest(event.target.value)}
      />
      {notice && <p className="ad-notice" role="status">{notice}</p>}
      <div className="row ad-request-foot">
        <span className="hint">{planning ? '요청을 읽는 중이에요 (5~10초)' : `${request.length} / ${MAX_REQUEST}`}</span>
        <button type="submit" className="primary" disabled={!request.trim() || planning}>
          {planning ? '읽는 중…' : '고치기'}
        </button>
      </div>
    </form>
  )
}
