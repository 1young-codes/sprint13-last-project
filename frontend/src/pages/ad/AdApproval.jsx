import { useState } from 'react'
import { proofUrl } from '../../api/adApi.js'
import { USE_SAMPLE } from '../../api/postApi.js'
import { proofLook } from '../../api/sampleAdServer.js'
import { MAX_REQUEST } from '../../adEdit.js'
import './AdApproval.css'

export default function AdApproval({ studio, elapsed }) {
  const { ad, submitting, advance, cancelCreate, showList, error } = studio
  const { phase, proofs = [], slogans = [] } = ad
  const waiting = ad.status === 'awaiting'
  const [editing, setEditing] = useState(!proofs.length)
  const [headline, setHeadline] = useState(ad.headline ?? '')
  const [style, setStyle] = useState(ad.style ?? '')
  const [selected, setSelected] = useState(phase === 'poster' ? ad.selected : proofs.at(-1))
  const [loaded, setLoaded] = useState(null)
  const step = waiting ? (editing ? 1 : 2) : phase === 'slogan' ? 1 : phase === 'lettering' ? 2 : 3
  const look = proofLook(selected)
  const text = headline.trim().replace(/\s+/g, ' ')
  const draw = () => advance('lettering', { headline: text, style })
  const same = proofs.length && text === ad.headline
  const busyText = step === 1 ? '상품에 맞는 슬로건을 찾고 있어요' : '확정한 슬로건으로 글자를 그리고 있어요'

  return (
    <section className="page ad-approval">
      <div className="ad-head">
        <button type="button" className="link" onClick={showList}>← 광고 목록</button>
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
            {elapsed}
            {!USE_SAMPLE && <span className="hint">{step === 1 ? '약 1분' : '한 장에 약 1~3분'} · 대기 시간 제외</span>}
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
            <div className="approval-proof">
              {USE_SAMPLE
                ? <strong style={{ color: look.headlineColor, fontFamily: look.headlineFont }}>{ad.headline}</strong>
                : <img key={selected} src={proofUrl(ad.ad_id, selected)} alt={ad.headline}
                    onLoad={() => setLoaded(selected)} onError={() => setLoaded(false)} />}
            </div>
            {loaded === false && <p role="alert">시안을 불러오지 못했어요. 광고를 다시 열어 주세요.</p>}
            {proofs.length > 1 && <div className="chips">{proofs.map((number, i) => (
              <button type="button" key={number} className={selected === number ? 'chip on' : 'chip'}
                aria-pressed={selected === number} onClick={() => { setLoaded(null); setSelected(number) }}
                disabled={selected === number}>시안 {i+1}</button>
            ))}</div>}
          </>}
          <label htmlFor="poster-style">{editing ? '원하는 글자 분위기' : '다른 시안에 적용할 분위기'} <small>선택</small></label>
          <input id="poster-style" value={style} maxLength={MAX_REQUEST} placeholder="예: 소스가 흐르는 듯한 주황빛 입체 글자"
            onChange={(event) => setStyle(event.target.value)} />
          <div className="approval-actions">
            {editing ? <>
              {proofs.length > 0 && <button type="button" className="link" onClick={() => {
                setHeadline(ad.headline); setEditing(false); setLoaded(null)
              }}>시안으로 돌아가기</button>}
              {!proofs.length && <button type="button" className="secondary" disabled={submitting}
                onClick={() => advance('slogan')}>슬로건 다시 받기</button>}
              <button type="button" className="primary" disabled={submitting || !text || text.length > 24}
                onClick={draw}>{same ? '글자 시안 추가하기' : '슬로건 확정하고 글자 만들기'}</button>
            </> : <>
              <button type="button" className="link" onClick={() => setEditing(true)}>슬로건 수정</button>
              <button type="button" className="secondary" disabled={submitting} onClick={draw}>글자 시안 추가하기</button>
              <button type="button" className="primary" disabled={submitting || (!USE_SAMPLE && loaded !== selected)}
                onClick={() => advance('poster', { selected })}>이 글자로 포스터 만들기</button>
            </>}
          </div>
          {editing && proofs.length > 0 && !same && <p className="hint">바꾼 문구를 확정하면 이전 글자 시안은 선택할 수 없어요.</p>}
        </div>
      )}
      <button type="button" className="link" disabled={submitting} onClick={cancelCreate}>제작 그만두기</button>
    </section>
  )
}
