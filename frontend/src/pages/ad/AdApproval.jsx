import { useState } from 'react'
import { proofUrl } from '../../api/adApi.js'
import { USE_SAMPLE } from '../../api/postApi.js'
import { proofLook } from '../../api/sampleAdServer.js'
import { MAX_REQUEST } from '../../adEdit.js'
import ProofEditor from './ProofEditor.jsx'
import './AdApproval.css'

export default function AdApproval({ studio, elapsed }) {
  const { ad, submitting, advance, cancelCreate, showList, error } = studio
  const { phase, proofs = [], slogans = [] } = ad
  const waiting = ad.status === 'awaiting'
  const [editing, setEditing] = useState(!proofs.length)
  const [headline, setHeadline] = useState(ad.headline ?? '')
  const [style, setStyle] = useState(ad.style ?? '')
  const [selected, setSelected] = useState(phase === 'poster' ? ad.selected : proofs.at(-1))
  const [loaded, setLoaded] = useState({})
  const [revising, setRevising] = useState(false)
  const step = waiting ? (editing ? 1 : 2) : phase === 'slogan' ? 1 : phase === 'lettering' ? 2 : 3
  const text = headline.trim().replace(/\s+/g, ' ')
  const draw = () => advance('lettering', { headline: text, style })
  const same = proofs.length && text === ad.headline
  const busyText = ad.progress?.revising ? '선택한 글자를 수정하고 있어요' : step === 1 ? '상품에 맞는 슬로건을 찾고 있어요' : '확정한 슬로건으로 글자를 그리고 있어요'

  return (
    <section className="page ad-approval">
      <div className="ad-head">
        <button type="button" className="link" onClick={showList}>{ad.portrait ? '← 편집으로' : '← 광고 목록'}</button>
        {studio.openPortrait && <button type="button" className="secondary" onClick={studio.openPortrait}>인물 포스터 만들기</button>}
        <h2>{ad.fields.product_name} 광고</h2>
      </div>
      <ol className="approval-steps" aria-label="광고 제작 순서">
        {['슬로건', '글자 디자인', '포스터'].map((label, i) =>
          <li key={label} aria-current={step === i+1 ? 'step' : undefined}>
            <span>{i < step-1 ? '✓' : i+1}</span>{label}
          </li>)}
      </ol>
      {USE_SAMPLE && <p className="hint">예시 모드입니다. 실제 이미지 생성 없이 순서를 확인할 수 있어요.</p>}
      {(error || ad.message) && <div role="alert" className="card error">{error || ad.message}</div>}
      {!waiting ? (
        <div className="card status" role="status">
          <span className="spinner" aria-hidden="true" />
          <div className="status-text">
            {ad.status === 'queued' ? `시작을 기다리고 있어요${ad.queue_position ? ' · 앞에 ' + ad.queue_position + '건' : ''}` : busyText}
            {step === 2 && ad.headline && <strong>{ad.headline}</strong>}
            {step === 2 && ad.progress?.candidate > 0 && <span>시안 {ad.progress.candidate} / {ad.progress.total}</span>}
            {elapsed}
            {!USE_SAMPLE && <span className="hint">{step === 1 ? '약 1분' : ad.progress?.revising ? '수정 시안 1개' : '시안 3개에 약 3~9분'} · 대기 시간 제외</span>}
          </div>
        </div>
      ) : (
        <div className="card approval-body">
          {editing ? <>
            <h2>어떤 문구로 시선을 끌까요?</h2>
            <p>마음에 드는 슬로건을 고르거나 직접 적어 주세요.</p>
            {slogans.map((slogan) => (
              <button key={slogan} className="approval-option" type="button" aria-pressed={text === slogan}
                onClick={() => setHeadline(slogan)}>{slogan}<span>{text === slogan ? '✓' : ''}</span></button>
            ))}
            <label htmlFor="poster-headline">슬로건 <small>{headline.length} / 24</small></label>
            <input id="poster-headline" value={headline} maxLength={24} placeholder="광고에 들어갈 문구"
              onChange={(event) => setHeadline(event.target.value)} />
          </> : <>
            <h2>이 글자로 포스터를 만들까요?</h2>
            <p>‘{ad.headline}’의 색과 질감을 그대로 사용해요. 철자도 확인해 주세요.</p>
            <div className="approval-gallery">
              {proofs.map((number, i) => {
                const look = proofLook(number)
                const active = selected === number
                const mark = ok => setLoaded(prev => ({ ...prev, [number]: ok }))
                return (
                  <button key={number} className="approval-proof" type="button" aria-pressed={active}
                    onClick={() => { if (!active) setRevising(false); setSelected(number) }}>
                    <span>시안 {i+1}{active && ' · 선택됨'}</span>
                    {USE_SAMPLE
                      ? <strong style={{ color: look.headlineColor, fontFamily: look.headlineFont }}>{ad.headline}</strong>
                      : <img src={proofUrl(ad.ad_id, number)} alt={ad.headline}
                          onLoad={() => mark(true)} onError={() => mark(false)} />}
                    {loaded[number] === false && <small role="alert">시안을 불러오지 못했어요.</small>}
                  </button>
                )
              })}
            </div>
          </>}
          {!editing && <ProofEditor key={selected} ad={ad} selected={selected} advance={advance}
            submitting={submitting} disabled={submitting || (!USE_SAMPLE && !loaded[selected])}
            open={revising} onOpen={setRevising} />}
          {!revising && <>
            <label htmlFor="poster-style">{editing ? '원하는 글자 분위기' : '다른 시안에 적용할 분위기'} <small>선택</small></label>
            <input id="poster-style" value={style} maxLength={MAX_REQUEST} placeholder="예: 소스가 흐르는 듯한 주황빛 입체 글자"
              onChange={(event) => setStyle(event.target.value)} />
            <div className="approval-actions">
              {editing ? <>
                {proofs.length > 0 && <button type="button" className="link" onClick={() => {
                  setHeadline(ad.headline); setEditing(false); setLoaded({})
                }}>시안으로 돌아가기</button>}
                {!proofs.length && <button type="button" className="secondary" disabled={submitting}
                  onClick={() => advance('slogan')}>슬로건 다시 받기</button>}
                <button type="button" className="primary" disabled={submitting || !text || text.length > 24}
                  onClick={draw}>{same ? '시안 3개 더 만들기' : '확정하고 시안 3개 만들기'}</button>
              </> : <>
                <button type="button" className="link" onClick={() => setEditing(true)}>슬로건 수정</button>
                <button type="button" className="secondary" disabled={submitting} onClick={draw}>시안 3개 더 만들기</button>
                <button type="button" className="primary" disabled={submitting || (!USE_SAMPLE && !loaded[selected])}
                  onClick={() => advance('poster', { selected })}>{ad.portrait ? '캔버스에 적용' : '이 글자로 포스터 만들기'}</button>
              </>}
            </div>
          </>}
          {editing && proofs.length > 0 && !same && <p className="hint">바꾼 문구를 확정하면 이전 글자 시안은 선택할 수 없어요.</p>}
        </div>
      )}
      <button type="button" className="link" disabled={submitting} onClick={cancelCreate}>제작 그만두기</button>
    </section>
  )
}
