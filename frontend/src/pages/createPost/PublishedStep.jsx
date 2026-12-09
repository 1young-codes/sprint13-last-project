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

  return (
    <>
      <div className="card done-banner" role="status">
        <strong>✓ 인스타그램에 게시글 {count}개를 올렸습니다{USE_SAMPLE ? ' (예시)' : ''}</strong>
        <span>아래는 손님이 가게 프로필에 들어왔을 때 보게 될 모습입니다. 내 피드에는 2개 모두 저장했습니다.</span>
        {/* 이 화면에서는 올린 글을 고칠 수 없어서, 고치는 곳을 알려 준다 (AD-80) */}
        <span>게시한 글은 인스타그램에서 고칠 수 있어요.</span>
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
            ) : null
            /* "다음 게시글이 여기에 쌓입니다" 상자는 뺐다 (12/9 재시연). 새 글은 맨 앞에 쌓이는데 상자는 맨 끝에 있어서 위치가 헷갈렸다 */
          }
        />
      </div>

      <div className="footer end">
        {/* "인스타그램에서 확인하기"는 뺐다 (AD-84). 버튼 하나가 늘 제품 소개 게시물로 가서, 피드 맨 왼쪽(활용 예시)을
            생각하고 누르면 다른 게시물이 열린 것처럼 보였다. 게시물마다 인스타그램에서 보기는 내 피드 탭에서 한다. */}
        <button type="button" className="secondary" onClick={() => onGoTo?.('feed')}>내 피드 보기</button>
        <button type="button" className="primary" onClick={onMore}>게시글 더 만들기</button>
      </div>
    </>
  )
}
