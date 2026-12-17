import LogoGenerator from './LogoGenerator.jsx'
import { MAX_STORE_BIO } from '../../api/storeApi.js'
import { USE_SAMPLE } from '../../api/postApi.js'
import { useStoreProfile } from '../../hooks/useStoreProfile.js'

// 가게 설정 ② 결과: 프로필 사진에 쓸 로고와 소개글.
// 인스타그램 API로는 프로필을 바꿀 수 없어서, 로고는 내려받고 소개글은 복사해 사장님이 인스타그램 앱에 직접 넣는다.
// 동작은 hooks/useStoreProfile.js가 맡고, 이 파일은 화면 모양만 맡는다.
//   store: 저장된 가게 정보, onSave(store): 저장하기, onUseBio(text): 고른 소개글을 한 줄 소개로 저장, onBack(): 입력으로
export default function ProfileResultStep({ logo, store, onSave, onUseBio, onBack }) {
  const { logos, chosen, chooseLogo, download, bios, bioState, makeBios, copied, copyFailed, copy } = useStoreProfile({ store, onSave })
  const loading = bioState === 'loading'

  return (
    <>
      <h1>프로필에 쓸 로고와 소개글</h1>
      <p className="lead">
        인스타그램 프로필은 앱에서 직접 바꿔야 합니다. 로고를 내려받고 소개글을 복사해서 인스타그램 앱의 "프로필 편집"에 넣어 주세요.
      </p>
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 소개글을 보여줍니다.</p>}

      {!USE_SAMPLE && <LogoGenerator key={store.name} store={store} onSave={onSave} logo={logo} />}

      {USE_SAMPLE && (
        <div className="card profile-card">
          <h2>글자 로고</h2>
          <p className="hint">마음에 드는 색을 고르세요. 인스타그램은 프로필 사진을 동그랗게 잘라 보여 줍니다.</p>
          <div className="logo-choices" role="group" aria-label="로고 색">
            {logos.map((logo) => (
              <button
                key={logo.id}
                type="button"
                aria-pressed={(USE_SAMPLE || !store.logoPath) && logo.id === chosen}
                className={`logo-choice${(USE_SAMPLE || !store.logoPath) && logo.id === chosen ? ' on' : ''}`}
                onClick={() => chooseLogo(logo.id)}
              >
                <img src={logo.url} alt={`${logo.label} 로고 미리보기`} />
                <span>{logo.label}</span>
              </button>
            ))}
          </div>
          <div className="footer">
            <span className="hint">가게 이름 글자로 만든 1080×1080 그림 파일(PNG)입니다.</span>
            <button type="button" className="primary" onClick={download}>글자 로고 내려받기</button>
          </div>
        </div>
      )}

      <div className="card profile-card">
        <h2>소개글</h2>
        <p className="hint">가게 이름, 업종, 분위기, 직접 쓴 소개로 후보를 만듭니다. 인스타그램 소개는 {MAX_STORE_BIO}자까지입니다.</p>

        {store.bio && (
          <ul className="bio-list">
            <BioItem label="저장된 한 줄 소개" text={store.bio} copied={copied === '저장된 한 줄 소개'} onCopy={copy} />
          </ul>
        )}

        <div className="footer">
          <span className="hint bio-wait" role="status">
            {loading && <><span className="spinner" aria-hidden="true" /> 소개글을 만들고 있어요 (15초쯤 걸려요).</>}
            {bioState === 'empty' && '소개글을 만들지 못했습니다. 잠시 뒤 다시 눌러 주세요.'}
          </span>
          <button type="button" className="secondary" disabled={loading} onClick={makeBios}>
            {bios.length ? '소개글 다시 만들기' : '소개글 만들기'}
          </button>
        </div>

        {bios.length > 0 && (
          <ul className="bio-list">
            {bios.map((bio, index) => (
              <BioItem
                key={bio}
                label={`후보 ${index + 1}`}
                text={bio}
                copied={copied === `후보 ${index + 1}`}
                onCopy={copy}
                onUse={bio === store.bio ? null : onUseBio}
              />
            ))}
          </ul>
        )}
        {copyFailed && <p className="error" role="alert">복사하지 못했습니다. 글을 길게 눌러(또는 끌어서) 직접 복사해 주세요.</p>}
      </div>

      <div className="card profile-card">
        <h2>인스타그램에 넣는 방법</h2>
        <ol className="how-to">
          <li>인스타그램 앱에서 내 프로필을 열고 "프로필 편집"을 누릅니다.</li>
          <li>프로필 사진을 눌러, 내려받은 로고 그림으로 바꿉니다.</li>
          <li>"소개" 칸에 복사한 소개글을 붙여 넣고 저장합니다.</li>
        </ol>
      </div>

      <div className="footer">
        <button type="button" className="secondary" onClick={onBack}>이전</button>
      </div>
    </>
  )
}

// 소개글 한 개: 글, 글자 수, 복사 버튼, (저장된 소개와 다른 후보일 때) 한 줄 소개로 저장 버튼
function BioItem({ label, text, copied, onCopy, onUse }) {
  return (
    <li className="bio-item">
      <span className="bio-label">{label} · {text.length} / {MAX_STORE_BIO}자</span>
      <p className="bio-text">{text}</p>
      <div className="row">
        <button type="button" className="secondary" onClick={() => onCopy(text, label)}>복사</button>
        {onUse && <button type="button" className="secondary" onClick={() => onUse(text)}>한 줄 소개로 저장</button>}
        <span className="hint" role="status">{copied ? '복사했습니다. 인스타그램 앱에 붙여 넣으세요.' : ''}</span>
      </div>
    </li>
  )
}
