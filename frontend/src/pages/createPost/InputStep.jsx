import PhotoDrop from '../../components/PhotoDrop.jsx'
import AnglePicker from '../../components/AnglePicker.jsx'
import UsageSuggestions from '../../components/UsageSuggestions.jsx'
import { estimateMinutes } from '../../anglePresets.js'

// 게시글 만들기 ① 입력 (컴퓨터 화면 모양). 동작은 hooks/useCreatePost.js의 값을 그대로 받는다.
//   post: useCreatePost()가 돌려준 값
export default function InputStep({ post }) {
  const {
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
    started,
    submitting,
    submitError,
    start,
    usageCount, // 만들 활용 예시 사진 장수 (메모 1장 + 고른 추천마다 1장, 서버와 같은 기준)
  } = post

  return (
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

      <label className="field-label" htmlFor="usageNote">활용 예시</label>
      <textarea
        id="usageNote"
        rows={2}
        placeholder="예: 소금구이로 구워 먹기"
        value={form.usageNote}
        onChange={(event) => setField('usageNote', event.target.value)}
      />
      <UsageSuggestions
        suggestions={suggestions}
        suggesting={suggesting}
        picked={form.usageSelections}
        onPick={pickSuggestion}
      />
      {/* 직접 적은 메모는 쉼표가 있어도 사진 1장이라(#73), 여러 장을 기대하지 않게 장수를 알려 준다 */}
      <p className="hint">추천을 고르거나 활용 방법을 직접 적어주세요. 사진은 고른 추천마다 1장, 직접 적은 내용은 쉼표가 있어도 통째로 1장 만듭니다.</p>

      <label className="field-label" htmlFor="tone">게시글 말투 <span className="optional">(선택)</span></label>
      <input
        id="tone"
        type="text"
        list="post-tones"
        placeholder="가게 설정 따르기"
        maxLength={150}
        value={form.tone}
        onChange={(event) => setField('tone', event.target.value)}
      />
      <datalist id="post-tones">
        <option value="밝고 활기차게" />
        <option value="차분하고 신뢰감 있게" />
        <option value="단골에게 말하듯 친근하게" />
        <option value="담백하고 간결하게" />
      </datalist>
      <p className="hint">이번 게시글에 쓸 말투를 고르거나 직접 적어 주세요. 비워 두면 가게 설정의 분위기를 따릅니다.</p>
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
      {/* 안 넣은 칸 안내는 빨간 글씨로 보인다 (12/9 재시연: 옅은 회색이라 눈에 잘 안 띄었다).
          다만 아무것도 안 넣은 처음 화면에서는 오류처럼 보이지 않게 회색으로 둔다 (12/10 회의) */}
      <span className={canStart || !started ? 'hint' : 'error'}>
        {canStart ? `다음을 누르면 게시글을 만들기 시작합니다. 약 ${estimateMinutes(angles.length, { usageCount })}분 걸립니다.` : `아직 안 넣은 칸: ${missing.join(', ')}`}
      </span>
      <button type="button" className="primary" disabled={!canStart || submitting} onClick={start}>
        {submitting ? '보내는 중…' : '다음'}
      </button>
    </div>
    </>
  )
}
