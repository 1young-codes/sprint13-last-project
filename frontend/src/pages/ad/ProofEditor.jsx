import { useState } from 'react'
import { planProof } from '../../api/adApi.js'
import { MAX_REQUEST } from '../../adEdit.js'

const labels = { color: '색상', shape: '형태', effect: '효과', size: '글자 크기' }

export default function ProofEditor({ ad, selected, advance, submitting, disabled, onOpen, open }) {
  const [plan, setPlan] = useState(null)
  const [scopes, setScopes] = useState([])
  const [request, setRequest] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function analyze() {
    onOpen(true)
    setBusy(true)
    setError('')
    setPlan(null)
    const result = await planProof(ad.ad_id, selected, { revision: ad.revision, request })
    setBusy(false)
    if (!result.ok) return setError(result.message)
    setPlan(result.body)
    setScopes(result.body.recommended)
  }

  if (!open) return <button type="button" className="secondary" disabled={disabled} onClick={analyze}>
    선택한 시안 수정
  </button>

  return (
    <section className="proof-editor" aria-label="글자 수정">
      <h3>시안 {ad.proofs.indexOf(selected)+1} 수정</h3>
      <label htmlFor="proof-request">어디를 바꿀까요?</label>
      <div className="proof-request">
        <input id="proof-request" placeholder={`예: 색은 그대로 두고 ‘${ad.headline.split(/\s+/).at(-1)}’만 키워줘`}
          value={request} maxLength={MAX_REQUEST} disabled={busy || submitting}
          onChange={e => { setRequest(e.target.value); setPlan(null) }} />
        <button type="button" className="secondary" onClick={analyze} disabled={busy || submitting}>수정안 받기</button>
      </div>
      {busy && <p role="status">선택한 시안의 글자와 색, 질감을 살펴보고 있어요.</p>}
      {error && <p role="alert">{error}</p>}
      {plan && <>
        <p>{plan.analysis}</p>
        <strong>체크한 항목만 바뀌고 원본은 그대로 남아요.</strong>
        {plan.recommended.length > 0 && <p>요청에 맞춰 {plan.recommended.map(key => labels[key]).join(' · ')} 항목을 선택했어요.</p>}
        {Object.entries(labels).map(([key, label]) => (
          <label key={key} className="proof-change">
            <input type="checkbox" disabled={submitting} checked={scopes.includes(key)}
              onChange={e => setScopes(e.target.checked ? [...scopes, key] : scopes.filter(k => k !== key))} />
            <strong>{label}</strong>
            <span>{key === 'color' && <i style={{ backgroundColor: plan.hex }} />}{plan[key]}</span>
          </label>
        ))}
      </>}
      <div className="approval-actions">
        <button type="button" className="link" disabled={submitting} onClick={() => onOpen(false)}>돌아가기</button>
        <button type="button" className="primary" disabled={!plan || !scopes.length || submitting}
          onClick={() => advance('revise', { selected, plan_id: plan.plan_id, scopes })}>수정 시안 1개 만들기</button>
      </div>
    </section>
  )
}
