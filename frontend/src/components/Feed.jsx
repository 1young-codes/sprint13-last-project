import { useEffect, useRef, useState } from 'react'

// 가게 프로필과 게시글 격자. 게시 뒤 화면과 "내 피드" 탭이 같이 쓴다.
// post 모양은 api/feedApi.js 참고.

const KIND_LABELS = { product: '제품 소개', usage: '활용 예시' }

// 인스타그램 게시물이 보여 주는 사진 비율 범위: 세로는 4:5까지, 가로는 1.91:1까지. 그 밖은 이 범위로 잘린다.
const MIN_RATIO = 4 / 5
const MAX_RATIO = 1.91

// 사진 가로·세로 크기로 크게 보기 사진 칸의 비율(가로/세로)을 정한다. 크기를 모르면 정사각형.
function photoRatio(width, height) {
  if (!width || !height) return 1
  return Math.min(MAX_RATIO, Math.max(MIN_RATIO, width / height))
}

// 프로필 위쪽: 로고, 가게 이름, 소개글(없으면 숨김), 게시물 수
export function ProfileHead({ storeName, bio, count }) {
  return (
    <header className="profile-head">
      <span className="avatar large">로고</span>
      <div>
        <strong>{storeName}</strong>
        {bio && <p className="profile-bio">{bio}</p>}
        {count !== undefined && <p className="profile-count">게시물 {count}</p>}
      </div>
    </header>
  )
}

// 게시글 격자 (최신이 앞). newCount: 앞에서 몇 개를 "새 게시물"로 표시할지, onOpen(post): 누르면 크게 보기
export function FeedGrid({ posts, newCount = 0, onOpen, tail }) {
  return (
    <div className="grid">
      {posts.map((post, index) => (
        <FeedTile key={post.id} post={post} isNew={index < newCount} onOpen={onOpen} />
      ))}
      {tail}
    </div>
  )
}

function FeedTile({ post, isNew, onOpen }) {
  const label = KIND_LABELS[post.kind] ?? '게시글'
  const content = (
    <>
      {isNew && <span className="tile-badge">새 게시물</span>}
      {post.images.length > 1 && <span className="tile-many" title={`사진 ${post.images.length}장`}>⧉ {post.images.length}</span>}
      {post.images[0] ? <img src={post.images[0]} alt={`${post.productName} ${label}`} /> : <span>[{label} 사진]</span>}
    </>
  )
  if (!onOpen) return <div className="tile">{content}</div>
  return (
    <button type="button" className="tile tile-button" onClick={() => onOpen(post)} aria-label={`${post.productName} ${label} 크게 보기`}>
      {content}
    </button>
  )
}

// 게시글 하나 크게 보기: 왼쪽 사진(여러 장이면 넘겨 보기), 오른쪽 문구. 휴대폰에서는 위아래로 놓인다.
//   onMakeAd(post): 이 게시글로 광고 만들기 (#74). 없으면 버튼을 숨긴다
export function FeedPostView({ post, storeName, onClose, onMakeAd }) {
  const [index, setIndex] = useState(0)
  const ref = useRef(null)
  const count = post.images.length

  // 피드 아래쪽 게시글을 눌러도 크게 보기가 보이도록 화면을 옮긴다.
  useEffect(() => {
    ref.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  }, [])
  const current = Math.min(index, Math.max(count - 1, 0))
  const label = KIND_LABELS[post.kind] ?? '게시글'

  // 인스타그램처럼 첫 장의 비율로 사진 칸을 잡는다 (AD-89). 정사각형으로 자르면 실제 게시물과 달라 보인다.
  // 여러 장이면 모든 장이 첫 장 비율 칸에 들어간다 (인스타그램도 같다).
  const [ratio, setRatio] = useState(null)
  function readRatio(event) {
    setRatio(photoRatio(event.currentTarget.naturalWidth, event.currentTarget.naturalHeight))
  }

  return (
    <article className="post feed-post" ref={ref}>
      <div className="post-photo" style={ratio ? { aspectRatio: ratio } : undefined}>
        {count > 0 ? (
          <img key={current} src={post.images[current]} alt={`${post.productName} ${label}`} onLoad={current === 0 ? readRatio : undefined} />
        ) : (
          <span>[{label} 사진]</span>
        )}
        {count > 1 && (
          <>
            <button type="button" className="slide-nav prev" aria-label="이전 사진" disabled={current === 0} onClick={() => setIndex(current - 1)}>
              ‹
            </button>
            <button type="button" className="slide-nav next" aria-label="다음 사진" disabled={current === count - 1} onClick={() => setIndex(current + 1)}>
              ›
            </button>
            <span className="slide-count">{current + 1} / {count}</span>
          </>
        )}
      </div>
      <div className="post-body">
        <header className="post-head">
          <span className="avatar">로고</span>
          <strong>{storeName}</strong>
          <span className={`badge ${post.kind}`}>{label}</span>
        </header>
        <div className="post-text">
          {post.caption ? <p>{post.caption}</p> : <p className="hint">문구가 없습니다.</p>}
          {post.hashtags.length > 0 && <p className="tags">{post.hashtags.join(' ')}</p>}
          <p className="hint">{new Date(post.createdAt).toLocaleString('ko-KR', { dateStyle: 'long', timeStyle: 'short' })}</p>
        </div>
        <div className="post-actions">
          {post.permalink && (
            <a className="button secondary" href={post.permalink} target="_blank" rel="noreferrer">
              인스타그램에서 보기
            </a>
          )}
          {onMakeAd && <button type="button" className="primary" onClick={() => onMakeAd(post)}>이 게시글로 광고 만들기</button>}
          <button type="button" className="secondary" onClick={onClose}>닫기</button>
        </div>
      </div>
    </article>
  )
}
