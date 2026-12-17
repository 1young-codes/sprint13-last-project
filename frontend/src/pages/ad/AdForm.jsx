import PhotoDrop from '../../components/PhotoDrop.jsx'
import { USE_SAMPLE } from '../../api/postApi.js'
import { createEstimate, LIMITS } from '../../adEdit.js'

// 광고 탭 ② 만들기 칸: 사진과 상품 정보. 필수는 사진·품목·가격 (계약 안건 2)
//   studio: useAdStudio()가 돌려준 값
export default function AdForm({ studio, openPortrait }) {
  const { form, setField, photoUrl, changePhoto, check, submitting, formError, startCreate, showList, ads } = studio

  function textField(key, label, placeholder, { optional = false, multiline = false } = {}) {
    const props = {
      id: `ad-${key}`,
      placeholder,
      maxLength: LIMITS[key],
      value: form[key],
      onChange: (event) => setField(key, event.target.value),
    }
    return (
      <>
        <label className="field-label" htmlFor={props.id}>
          {label} {optional && <span className="optional">(선택)</span>}
        </label>
        {multiline ? <textarea rows={2} {...props} /> : <input type="text" {...props} />}
      </>
    )
  }

  return (
    <section className="page">
      <div className="ad-head">
        {ads?.length > 0 && <button type="button" className="link" onClick={showList}>← 광고 목록</button>}
      </div>
      <button type="button" className="secondary" onClick={openPortrait}>인물 포스터 만들기</button>
      <h1>광고로 만들 제품을 알려주세요</h1>
      <p className="lead">슬로건을 고르고 글자 디자인을 확인한 다음, 포스터를 완성해요.</p>
      <div className="card form">
        <label className="field-label">제품 사진</label>
        <PhotoDrop previewUrl={photoUrl} onChange={changePhoto} />

        <div className="fields">
          <div className="field">{textField('productName', '품목', '예: 자연산 도미')}</div>
          <div className="field">{textField('unit', '단위', '예: 1마리, 500g', { optional: true })}</div>
          <div className="field">
            <label className="field-label" htmlFor="ad-price">가격 (원)</label>
            <input
              id="ad-price"
              type="text"
              inputMode="numeric"
              placeholder="예: 25000"
              value={form.price}
              aria-invalid={check.priceError}
              onChange={(event) => setField('price', event.target.value)}
            />
            {check.priceError && <p className="error">0보다 큰 숫자로만 적어주세요. 예: 25000</p>}
          </div>
        </div>

        {!USE_SAMPLE && (
          <fieldset className="ad-designs">
            <legend className="field-label">포스터 비율</legend>
            <div className="chips">
              {['1:1', '4:5', '9:16'].map((ratio) => (
                <button key={ratio} type="button" aria-pressed={form.ratio === ratio}
                  className={form.ratio === ratio ? 'chip on' : 'chip'}
                  onClick={() => setField('ratio', ratio)}>{ratio}</button>
              ))}
            </div>
            <p className="hint">{{ '1:1': '정사각형 · 2048 × 2048', '4:5': '세로 피드 · 1792 × 2240', '9:16': '스토리 · 1440 × 2560' }[form.ratio]}</p>
          </fieldset>
        )}
        {!USE_SAMPLE && (
          <fieldset className="ad-designs">
            <legend className="field-label">최종 포스터 시안 수</legend>
            <div className="chips">
              {[1, 2, 3].map((count) => (
                <button key={count} type="button" aria-pressed={form.designs === count}
                  className={form.designs === count ? 'chip on' : 'chip'}
                  onClick={() => setField('designs', count)}>{count}개</button>
              ))}
            </div>
            <p className="hint">글자 확정 후 {createEstimate(form.designs)}. 검수에 통과한 시안만 보여드려요.</p>
          </fieldset>
        )}
        {textField('idea', '원하는 분위기', '예: 햇살 드는 나무 식탁 위', { optional: true })}
        <p className="hint">광고 배경과 느낌을 한 줄로 적어주세요. 비워 두면 알아서 정합니다.</p>
        {textField('usageExample', '활용 예시 또는 한 줄 소개', '예: 회, 소금구이', { optional: true, multiline: true })}
        {textField('notes', '기타', "예: 오늘 새벽 들어온 것, '최고' 같은 표현은 빼주세요", { optional: true, multiline: true })}
      </div>
      {formError && <div className="card status error" role="alert">{formError}</div>}
      <div className="footer">
        <span className="hint">
          {check.canStart
            ? '첫 단계에서는 문구 후보만 만들어요.'
            : check.missing.length > 0
              ? `아직 안 넣은 칸: ${check.missing.join(', ')}`
              : check.tooLong.length > 0
                ? `너무 긴 칸: ${check.tooLong.join(', ')}`
                : '가격을 확인해 주세요.'}
        </span>
        <button type="button" className="primary" disabled={!check.canStart || submitting} onClick={startCreate}>
          {submitting ? '보내는 중…' : '슬로건 만들기'}
        </button>
      </div>
    </section>
  )
}
