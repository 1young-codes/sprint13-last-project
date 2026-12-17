import { USE_SAMPLE } from '../../api/postApi.js'
import { versionName } from '../../adEdit.js'

// 광고 탭 ① 목록: 다 만든 광고를 최신순으로 보여 주고, 누르면 그 광고를 연다.
//   studio: useAdStudio()가 돌려준 값
export default function AdList({ studio, openPortrait }) {
  const { ads, listNotice, pendingAdId, newAd, openAd } = studio

  return (
    <section className="page">
      <div className="ad-title">
        <div>
          <h1>광고 만들기</h1>
          <p className="lead">사진 한 장으로 글자와 배경이 들어간 광고 사진을 만들고, 말로 고칠 수 있어요.</p>
        </div>
        <button type="button" className="secondary" onClick={openPortrait}>인물 포스터 만들기</button>
        <button type="button" className="primary" onClick={newAd}>새 광고 만들기</button>
      </div>
      {USE_SAMPLE && <p className="hint">지금은 서버 없이 예시 광고를 보여줍니다.</p>}
      {listNotice && <p className="ad-notice" role="status">{listNotice}</p>}

      {pendingAdId && (
        <div className="card ad-pending">
          <span>만들던 광고가 있어요.</span>
          <button type="button" className="secondary" onClick={() => openAd(pendingAdId)}>보러 가기</button>
        </div>
      )}

      {ads === null && <p className="hint">광고 목록을 불러오는 중…</p>}
      {ads?.length === 0 && !pendingAdId && <div className="card ad-empty-list">아직 만든 광고가 없어요. "새 광고 만들기"를 눌러 시작하세요.</div>}
      {ads?.length > 0 && (
        <ul className="ad-grid">
          {ads.map((item) => (
            <li key={item.ad_id}>
              <button type="button" className="ad-tile" onClick={() => openAd(item.ad_id)}>
                <img src={item.image_url} alt={`${item.product_name} 광고`} loading="lazy" />
                <strong>{item.product_name}</strong>
                <span className="hint">
                  {item.candidate ? `시안 ${item.candidate}` : versionName(item.edit_number ? `v${item.edit_number}` : item.current)} · 버전 {item.version_count}개
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
