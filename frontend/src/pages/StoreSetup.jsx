import { useState } from 'react'
import { USE_SAMPLE } from '../api/postApi.js'
import { useLogo } from '../hooks/useLogo.js'
import Stepper from '../components/Stepper.jsx'
import { MAX_STORE_BIO, MAX_STORE_DETAIL, MAX_STORE_NAME } from '../api/storeApi.js'
import { useStoreForm } from '../hooks/useStoreForm.js'
import ProfileResultStep from './storeSetup/ProfileResultStep.jsx'

// 가게 설정 (처음 한 번): ① 입력 → ② 결과
// ① 가게 정보와 로고 모양을 입력하고 다음을 누르면 로고 생성을 요청한다. ② 프로필 사진에 쓸 로고와 소개글을 보여 준다(storeSetup/ProfileResultStep.jsx).
// 동작은 hooks/useStoreForm.js가 맡고, 이 파일은 컴퓨터 화면의 모양만 맡는다.
//   store: 저장된 가게 정보, onSave(store): 저장하기
export default function StoreSetup({ store, onSave }) {
  const { name, setName, bio, setBio, category, setCategory, mood, setMood, options, setOption, canSave, savedNote, save } = useStoreForm({ store, onSave })
  const logo = useLogo()
  const canNext = Boolean(name.trim() && (USE_SAMPLE || category.trim())) && !logo.action
  const [step, setStep] = useState('input') // 'input' | 'result'

  function submit(event) {
    event.preventDefault()
    save()
  }

  function next() {
    if (!canNext) return
    const saved = save()
    setStep('result')
    if (!USE_SAMPLE) logo.start(saved)
  }

  // 결과에서 고른 소개글을 한 줄 소개로 저장한다. 입력 칸에도 같은 글을 넣어 두어야 돌아왔을 때 예전 글로 덮어쓰지 않는다
  function applyBio(text) {
    onSave({ ...store, bio: text })
    setBio(text)
  }

  if (step === 'result') {
    return (
      <section className="page">
        <Stepper steps={['입력', '결과']} current={1} />
        <ProfileResultStep logo={logo} store={store} onSave={onSave} onUseBio={applyBio} onBack={() => setStep('input')} />
      </section>
    )
  }

  return (
    <section className="page">
      <Stepper steps={['입력', '결과']} current={0} />
      <h1>가게를 알려주세요</h1>
      <p className="lead">처음 한 번만 입력합니다. 이 정보로 프로필 사진에 쓸 로고와 소개글을 만듭니다.</p>

      <form className="card form store-form" onSubmit={submit}>
        <label className="field-label" htmlFor="storeName">가게 이름</label>
        <input
          id="storeName"
          type="text"
          placeholder="예: 바다수산"
          maxLength={MAX_STORE_NAME}
          value={name}
          onChange={(event) => setName(event.target.value)}
        />
        <p className="hint">게시글 위쪽과 가게 프로필에 이 이름이 나옵니다.</p>

        <label className="field-label" htmlFor="storeBio">
          한 줄 소개 <span className="optional">(선택)</span>
        </label>
        <textarea
          id="storeBio"
          rows={2}
          placeholder="예: 매일 새벽 들여오는 동네 수산입니다. 영업 오전 9시~오후 8시"
          maxLength={MAX_STORE_BIO}
          value={bio}
          onChange={(event) => setBio(event.target.value)}
        />
        <p className="hint">가게 프로필의 이름 아래에 나옵니다. {bio.length} / {MAX_STORE_BIO}자</p>

        <label className="field-label" htmlFor="storeCategory">
          업종 <span className="optional">{USE_SAMPLE ? '(선택)' : '(필수)'}</span>
        </label>
        <input
          id="storeCategory"
          aria-required={!USE_SAMPLE}
          type="text"
          placeholder="예: 수산물 가게"
          maxLength={MAX_STORE_DETAIL}
          value={category}
          onChange={(event) => setCategory(event.target.value)}
        />

        <label className="field-label" htmlFor="storeMood">
          분위기 <span className="optional">(선택)</span>
        </label>
        <input
          id="storeMood"
          type="text"
          placeholder="예: 친근하게, 믿음직하게"
          maxLength={MAX_STORE_DETAIL}
          value={mood}
          onChange={(event) => setMood(event.target.value)}
        />
        <p className="hint">업종과 분위기는 로고와 소개글을 만들 때 씁니다.</p>

        {!USE_SAMPLE && (
          <>
            <h2 className="field-label">AI 로고 설정</h2>
            <div className="logo-options">
              <label>로고 모양
                <select name="logo_type" value={options.logo_type} onChange={setOption}>
                  <option value="symbol_only">그림만</option>
                  <option value="symbol_with_text">그림과 가게 이름</option>
                  <option value="wordmark">가게 이름만</option>
                </select>
              </label>
              <label>원하는 색 (선택)
                <input type="text" name="colors" value={options.colors} onChange={setOption} maxLength={MAX_STORE_BIO} placeholder="예: 남색과 흰색" />
              </label>
              <label>피할 요소 (선택)
                <input type="text" name="avoid" value={options.avoid} onChange={setOption} maxLength={MAX_STORE_BIO} placeholder="예: 복잡한 무늬" />
              </label>
            </div>
            <p className="hint">‘다음’을 누르면 저장 후 로고 4개를 만듭니다. 대기 시간 외에 약 12분 걸립니다. 입력이 같으면 이전 작업을 이어서 봅니다.</p>
          </>
        )}

        <div className="footer">
          <span className="hint" role="status">
            {savedNote ? '저장했습니다.' : !name.trim() ? '가게 이름을 입력해 주세요.' : !USE_SAMPLE && !category.trim() ? '로고를 만들려면 업종을 입력해 주세요.' : ''}
          </span>
          <div className="row">
            <button type="submit" className="secondary" disabled={!canSave}>저장</button>
            <button type="button" className="primary" disabled={!canNext} onClick={next}>다음</button>
          </div>
        </div>
      </form>
    </section>
  )
}
