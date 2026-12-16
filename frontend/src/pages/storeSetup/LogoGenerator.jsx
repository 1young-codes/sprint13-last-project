import { useState } from 'react'
import { absolute } from '../../api/postApi.js'
import { downloadImage } from '../../api/downloadImage.js'
import { MAX_STORE_BIO } from '../../api/storeApi.js'
import { useLogo } from '../../hooks/useLogo.js'
import { logoFileName } from '../../storeProfile.js'

export default function LogoGenerator({ store, onSave, onBack }) {
  const { job, waiting, action, error, start, cancel, refresh } = useLogo(store.name)
  const [downloadError, setDownloadError] = useState(false)
  const paths = job?.paths || []
  const selected = paths.find(path => path === store.logoPath)
  const busy = waiting || action === 'starting'

  function submit(event) {
    event.preventDefault()
    setDownloadError(false)
    start(store, new FormData(event.currentTarget))
  }

  async function download() {
    const ok = await downloadImage(absolute(selected), logoFileName(store.name))
    setDownloadError(!ok)
  }

  return (
    <section className="card profile-card">
      <h2>AI 로고 만들기</h2>
      {!store.category && !busy && (
        <p className="hint">업종을 저장하면 가게에 맞는 로고를 만들 수 있어요. <button className="link" onClick={onBack}>업종 입력하기</button></p>
      )}
      {store.category && (
        <form onSubmit={submit} hidden={busy}>
          <p className="hint">{store.name} · {store.category} 정보로 투명 배경 로고 4개를 만듭니다.</p>
          <div className="logo-options">
            <label>로고 모양
              <select name="logo_type">
                <option value="symbol_only">그림만</option>
                <option value="symbol_with_text">그림과 가게 이름</option>
                <option value="wordmark">가게 이름만</option>
              </select>
            </label>
            <label>원하는 색 (선택)
              <input type="text" name="colors" maxLength={MAX_STORE_BIO} placeholder="예: 남색과 흰색" />
            </label>
            <label>피할 요소 (선택)
              <input type="text" name="avoid" maxLength={MAX_STORE_BIO} placeholder="예: 복잡한 무늬" />
            </label>
          </div>
          <div className="footer">
            <span className="hint">약 20분 걸리며 대기 시간은 별도입니다.</span>
            <button className={paths.length ? 'secondary' : 'primary'} type="submit">
              {paths.length ? 'AI 로고 다시 만들기' : 'AI 로고 생성하기'}
            </button>
          </div>
        </form>
      )}
      {busy && (
        <div className="footer">
          <span role="status" className="hint">
            {!error && <span className="spinner" aria-hidden="true" />}{' '}
            {error ? '작업 상태를 확인하지 못했습니다.' : action === 'cancelling' ? '취소하고 있어요.' : job?.status === 'queued'
              ? '대기 중 · 앞선 작업 ' + (job.queue_position ?? 0) + '건'
              : action === 'starting' ? '요청을 보내고 있어요.' : '로고를 만들고 있어요.'}
            {' '}다른 화면에 다녀와도 결과를 볼 수 있어요.
          </span>
          <button className="secondary" disabled={!!action} onClick={cancel}>생성 취소</button>
        </div>
      )}
      {error && <p role="alert" className="error">{error} {waiting && <button className="link" onClick={refresh}>상태 다시 확인</button>}</p>}
      {job?.status === 'failed' && <p role="alert" className="error">{job.message || '로고를 만들지 못했습니다.'}</p>}
      {job?.status === 'cancelled' && <p role="status" className="hint">로고 생성을 취소했습니다.</p>}
      {paths.length > 0 && (
        <>
          <div className="logo-choices" role="group" aria-label="생성한 로고">
            {paths.map((path, i) => (
              <button key={path} type="button" aria-pressed={selected === path}
                className={'logo-choice' + (selected === path ? ' on' : '')}
                onClick={() => { onSave({ ...store, logoPath: path }); setDownloadError(false) }}>
                <img src={absolute(path)} alt="" />
                후보 {i + 1}
              </button>
            ))}
          </div>
          <div className="footer">
            <span className="hint">후보를 누르면 게시글과 내 피드에 표시됩니다.</span>
            <button className="primary" disabled={!selected} onClick={download}>AI 로고 내려받기</button>
          </div>
          {downloadError && <p className="error" role="alert">로고를 내려받지 못했습니다. 다시 시도해 주세요.</p>}
        </>
      )}
    </section>
  )
}
