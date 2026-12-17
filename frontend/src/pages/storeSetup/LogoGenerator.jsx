import { useState } from 'react'
import { absolute } from '../../api/postApi.js'
import { downloadLogo } from '../../api/logoPackage.js'
import { formatElapsed } from '../../postForm.js'

const ESTIMATE_MINUTES = 12 // 4장·MOSS 30단계 서버 실측 720초. 대기 시간 제외

function LogoProgress({ job, count, action, error, cancel }) {
  const progress = job?.progress
  const queued = job?.status === 'queued'
  const total = progress?.total ?? 4
  const step = progress?.step ?? 0
  const steps = progress?.steps ?? 0
  const drawing = progress?.stage === 'drawing' && steps > 0
  const done = count === total
  const current = progress?.stage === 'planning' ? 0 : done ? 3 : count < 2 ? 1 : 2
  const phases = ['구상', '후보 1·2', '후보 3·4', '마무리']
  const created = job?.created
  // 이전 서버는 가상 머신의 등록 시각만 제공한다. 이때는 대기를 포함한 경과 시간만 표시한다.
  const registered = created ? Date.parse(created + 'Z') : NaN
  const elapsed = job?.elapsed_seconds
  const seconds = elapsed ?? (Number.isFinite(registered) ? Math.max(0, (job.checkedAt - registered) / 1000) : 0)
  const left = Math.ceil(ESTIMATE_MINUTES - seconds / 60)
  let label = '로고를 만들고 있어요'
  if (error) label = '작업 상태를 확인하지 못했습니다'
  else if (action === 'cancelling') label = '생성을 취소하고 있어요'
  else if (action === 'starting') label = '요청을 보내고 있어요'
  else if (queued) label = '대기 중 · 앞선 작업 ' + (job.queue_position ?? 0) + '건'
  else if (progress?.stage === 'planning') label = '가게 정보로 로고를 구상하고 있어요'
  else if (done) label = '모든 후보를 완성하고 작업을 정리하고 있어요'
  else if (progress?.stage === 'loading') label = '후보 ' + (count + 1) + ' 준비 중'
  else if (progress?.stage === 'cutout') label = '후보 ' + (count + 1) + ' 배경 분리 중'
  else if (drawing) label = '후보 ' + (count + 1) + ' 생성 중 · ' + step + '/' + steps + ' 스텝'

  return (
    <div className="logo-progress">
      <div className="logo-progress-head">
        <strong role="status">{label}</strong>
        {progress && <span>{count}/{total}개 완성</span>}
      </div>
      {progress && (
        <ol className="logo-phases" aria-label="로고 생성 단계">
          {phases.map((phase, i) => (
            <li key={phase} className={i < current ? 'done' : ''} aria-current={i === current ? 'step' : undefined}>
              {i < current ? '✓ ' : ''}{phase}
            </li>
          ))}
        </ol>
      )}
      {!error && <progress aria-label={label} value={drawing ? step : undefined} max={drawing ? steps : 1} />}
      <div className="footer">
        <div className="hint">
          <strong>예상 약 {ESTIMATE_MINUTES}분</strong> (대기 제외)
          {seconds > 0 && <> · {elapsed == null && '접수 후 '}{formatElapsed(seconds * 1000)} 경과</>}
          {elapsed != null && !done && (left > 0 ? ' · 약 ' + left + '분 남음' : ' · 예상보다 오래 걸리고 있어요')}
          {job?.status === 'running' && !progress && <div>현재 서버에서는 생성이 끝난 뒤 후보를 한꺼번에 보여 줍니다.</div>}
        </div>
        <button className="secondary" disabled={!!action} onClick={cancel}>생성 취소</button>
      </div>
    </div>
  )
}

export default function LogoGenerator({ store, onSave, logo }) {
  const { job, waiting, action, error, start, cancel, refresh } = logo
  const [downloading, setDownloading] = useState(false)
  const [downloadError, setDownloadError] = useState(false)
  const paths = job?.paths || []
  const selected = paths.find(path => path === store.logoPath)
  const busy = waiting || action === 'starting'

  async function download() {
    setDownloading(true)
    setDownloadError(false)
    const ok = await downloadLogo(absolute(selected), store.name)
    setDownloading(false)
    setDownloadError(!ok)
  }

  return (
    <section className="card profile-card">
      <h2>AI 로고</h2>
      <p className="hint">{store.name} · {store.category} 정보로 투명 배경 로고를 만듭니다.</p>
      {!busy && (
        <div className="footer">
          <span className="hint">
            {paths.length
              ? '모양이나 색을 바꾸려면 이전 단계로 돌아가세요.'
              : '버튼을 누르면 로고 4개를 만듭니다. 대기 시간 외에 약 12분 걸립니다.'}
          </span>
          <button
            className={paths.length ? 'secondary' : 'primary'}
            onClick={() => { setDownloadError(false); start(store, Boolean(job)) }}
          >
            {paths.length ? 'AI 로고 다시 만들기' : job?.status === 'failed' || error ? '다시 시도' : 'AI 로고 만들기'}
          </button>
        </div>
      )}
      {busy && <LogoProgress job={job} count={paths.length} action={action} error={error} cancel={cancel} />}
      {error && <p role="alert" className="error">{error} {waiting && <button className="link" onClick={refresh}>상태 다시 확인</button>}</p>}
      {job?.status === 'failed' && <p role="alert" className="error">{job.message || '로고를 만들지 못했습니다.'}</p>}
      {job?.status === 'cancelled' && <p role="status" className="hint">로고 생성을 취소했습니다.</p>}
      {(paths.length > 0 || (busy && job?.progress)) && (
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
            {busy && job?.progress && Array.from({ length: job.progress.total - paths.length }, (_, index) => (
              <div key={index} className="logo-choice pending">
                <span aria-hidden="true">{paths.length + index + 1}</span>
                {index === 0 && job.progress.stage !== 'planning' ? '생성 중' : '대기 중'}
              </div>
            ))}
          </div>
          {paths.length > 0 && <div className="footer">
            <span className="hint">선택한 로고를 게시글과 내 피드에 표시합니다. 흰 배경 그림 파일(PNG)로 내려받습니다.</span>
            <button className="primary" disabled={!selected || downloading} onClick={download}>
              {downloading ? '로고 준비 중…' : 'AI 로고 내려받기'}
            </button>
          </div>}
          {downloadError && <p className="error" role="alert">로고를 내려받지 못했습니다. 다시 시도해 주세요.</p>}
        </>
      )}
    </section>
  )
}
