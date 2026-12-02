import { FeedGrid, ProfileHead } from '../../components/Feed.jsx'
import { USE_SAMPLE } from '../../api/postApi.js'

// 게시글 만들기 ③ 게시 (컴퓨터 화면 모양)

// 게시 뒤: 방금 올린 2개에 "새 게시물" 표시, 그 뒤에 예전 게시글이 이어진다 (최대 4개 더)
const PREVIOUS_SHOWN = 4

export default function PublishedStep({ storeName, storeBio, feed, published, onMore, onGoTo }) {
  const shown = feed.slice(0, 2 + PREVIOUS_SHOWN)
  const product = published?.product
  const usage = published?.usage
  const count = [product, usage].filter((item) => item?.ok).length
  const link = product?.permalink || (usage?.ok && usage.permalink) || null

  return (
    <>
      <div className="card done-banner" role="status">
        <strong>✓ 인스타그램에 게시글 {count}개를 올렸습니다{USE_SAMPLE ? ' (예시)' : ''}</strong>
        <span>아래는 손님이 가게 프로필에 들어왔을 때 보게 될 모습입니다. 내 피드에는 2개 모두 저장했습니다.</span>
      </div>
      {usage && !usage.ok && (
        <p className={usage.skipped ? 'hint' : 'error'}>{usage.skipped ? usage.message : `활용 예시는 올리지 못했습니다. ${usage.message}`}</p>
      )}

      <div className="card profile">
        <ProfileHead storeName={storeName} bio={storeBio} count={feed.length} />
        <FeedGrid
          posts={shown}
          newCount={2}
          tail={
            feed.length > shown.length ? (
              <button type="button" className="tile empty tile-button" onClick={() => onGoTo?.('feed')}>
                내 피드에서 {feed.length - shown.length}개 더 보기
              </button>
            ) : (
              <div className="tile empty">다음 게시글이 여기에 쌓입니다</div>
            )
          }
        />
      </div>

      <div className="footer end">
        {/* 올라갔지만 게시물 주소를 못 받으면 링크를 숨긴다 (원영님 안내) */}
        {link && (
          <a className="button secondary" href={link} target="_blank" rel="noreferrer">
            인스타그램에서 확인하기
          </a>
        )}
        <button type="button" className="secondary" onClick={() => onGoTo?.('feed')}>내 피드 보기</button>
        <button type="button" className="primary" onClick={onMore}>게시글 더 만들기</button>
      </div>
    </>
  )
}
