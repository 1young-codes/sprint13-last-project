import StoreAvatar from './StoreAvatar.jsx'
import { useEffect, useState } from 'react'
import { postSlides, usageSlides } from '../postSlides.js'
import { formatDuration, redoSeconds } from '../anglePresets.js'

// 인스타그램 PC 화면처럼 왼쪽 사진, 오른쪽 문구로 보여주는 게시글 카드.
// kind: 'product'(제품 소개) 또는 'usage'(활용 예시)
// result: 서버 응답의 product_photo 또는 usage_example
// 제품 소개는 사진 여러 장을 옆으로 넘겨 보고(캐러셀), 어색한 사진은 체크를 꺼서 뺀다.
// 활용 예시도 고른 활용 예시마다 한 장씩 옆으로 넘겨 본다. 활용 예시 사진은 모두 올라가서 뺄 수 없다(locked).
//   pendingAngles: 아직 만드는 중인 각도 id 목록, excluded: 뺀 사진 key 목록, onToggle(key)
//   locked: 뺄 수 없는 사진 key 목록 (인스타그램에 올라가는 대표 사진)
// 다시 만들기 (없으면 버튼이 꺼져 있다):
//   canRedo: 지금 다시 만들 수 있는지 (다 만들어졌고 게시 중이 아닐 때)
//   canRedoPhoto: 사진을 다시 만들 수 있는지 (활용 예시 사진을 안 만드는 서버면 활용 예시는 false)
//   onRedoPhoto(slideKey): 지금 보고 있는 사진 다시 만들기. 활용 예시는 그 활용 예시 이름
//     대표 사진은 다시 만들 수 없다(#48): 보정에 시드가 없어 같은 사진이 나오고, 보정이 실패해도 원본을 쓴다.
//   onRewrite(request): 이 게시글 문구 고치기
//   redoingKey: 다시 만드는 중인 사진 key, redoingCaption: 이 게시글 문구를 다시 쓰는 중인지
const LABELS = {
  product: { badge: '제품 소개', empty: '[보정된 제품 사진]' },
  usage: { badge: '활용 예시', empty: '[제품 활용 예시 사진]' },
}

export default function PostCard({
  kind,
  storeName,
  result,
  pendingAngles = [],
  excluded = [],
  locked = [],
  onToggle,
  canRedo = false,
  canRedoPhoto = true,
  onRedoPhoto,
  onRewrite,
  redoingKey = null,
  redoingCaption = false,
}) {
  const label = LABELS[kind]
  const slides = kind === 'usage' ? usageSlides(result) : postSlides(result, pendingAngles)
  const urls = slides.map((item) => item.url).filter(Boolean).join(' ')
  // 다 만든 사진은 미리 받아 둔다. 넘길 때마다 받기 시작하면 서버 사진이 5~10초 회색 빈칸으로 보였다 (12/9 재시연)
  useEffect(() => {
    for (const url of urls.split(' ').filter(Boolean)) new Image().src = url
  }, [urls])
  const [index, setIndex] = useState(0)
  const current = Math.min(index, slides.length - 1)
  const slide = slides[current]
  const many = slides.length > 1
  const included = !excluded.includes(slide.key)
  const [editing, setEditing] = useState(false) // 문구 고치기 칸을 열었는지
  const [request, setRequest] = useState('')
  const photoKey = slide.key
  const isMainPhoto = kind === 'product' && photoKey === 'original'
  const photoReady = canRedo && canRedoPhoto && !isMainPhoto && !slide.pending
  const photoTime = formatDuration(
    redoSeconds({ kind: 'photo', post: kind === 'usage' ? 'usage_example' : 'product_photo', angle: slide.key === 'original' ? null : slide.key }),
  )

  function rewrite(event) {
    event.preventDefault()
    onRewrite?.(request.trim())
    setEditing(false)
    setRequest('')
  }

  return (
    <article className="post">
      <div className="post-photo">
        <SlideView
          slide={slide.key === redoingKey ? { ...slide, pending: true, redo: true, label: isMainPhoto ? '대표' : slide.label } : slide}
          empty={label.empty}
          dimmed={many && slide.url && !included}
        />

        {many && (
          <>
            <button
              type="button"
              className="slide-nav prev"
              aria-label="이전 사진"
              disabled={current === 0}
              onClick={() => setIndex(current - 1)}
            >
              ‹
            </button>
            <button
              type="button"
              className="slide-nav next"
              aria-label="다음 사진"
              disabled={current === slides.length - 1}
              onClick={() => setIndex(current + 1)}
            >
              ›
            </button>
            <span className="slide-count">{current + 1} / {slides.length}</span>
            <div className="slide-dots" aria-hidden="true">
              {slides.map((item, i) => (
                <span key={item.key} className={[i === current && 'on', excluded.includes(item.key) && 'off'].filter(Boolean).join(' ')} />
              ))}
            </div>
          </>
        )}
      </div>

      <div className="post-body">
        <header className="post-head">
          <StoreAvatar />
          <strong>{storeName}</strong>
          <span className={`badge ${kind}`}>{label.badge}</span>
        </header>

        {many && (
          <div className="slide-check">
            <span className="slide-name">{slide.label}</span>
            {slide.url && locked.includes(slide.key) ? (
              <span className="hint">인스타그램에 올라가는 사진</span>
            ) : slide.url ? (
              <label>
                <input type="checkbox" checked={included} onChange={() => onToggle?.(slide.key)} />
                이 사진 넣기
              </label>
            ) : (
              <span className="hint">{slide.pending ? '만드는 중' : '넣을 수 없음'}</span>
            )}
          </div>
        )}

        {result.error ? (
          <p className="error">{result.error}</p>
        ) : (
          <div className="post-text">
            {redoingCaption || !result.caption ? (
              <p className="hint">{redoingCaption ? '문구를 다시 쓰는 중입니다…' : '문구를 만드는 중입니다…'}</p>
            ) : (
              <p>{result.caption}</p>
            )}
            {!redoingCaption && result.hashtags?.length > 0 && <p className="tags">{result.hashtags.join(' ')}</p>}
          </div>
        )}
        <div className="post-icons" aria-hidden="true">
          <span>♡</span>
          <span>💬</span>
          <span className="right">🔖</span>
        </div>
        {editing && (
          <form className="rewrite" onSubmit={rewrite}>
            <input
              type="text"
              aria-label="문구를 어떻게 고칠까요"
              placeholder="예: 더 짧게, 더 친근하게"
              value={request}
              onChange={(event) => setRequest(event.target.value)}
              autoFocus
            />
            <button type="submit" className="primary">다시 쓰기</button>
            <button type="button" className="secondary" onClick={() => setEditing(false)}>취소</button>
            <p className="hint rewrite-hint">비워 두면 같은 조건으로 다시 써요.</p>
          </form>
        )}
        <div className="post-actions">
          <button
            type="button"
            className="secondary"
            disabled={!photoReady || !onRedoPhoto}
            title={photoTitle({ canRedo, canRedoPhoto, isMainPhoto, photoTime })}
            onClick={() => onRedoPhoto?.(photoKey)}
          >
            사진 다시 만들기
          </button>
          <button
            type="button"
            className="secondary"
            disabled={!canRedo || !onRewrite || editing}
            title={canRedo ? '이 게시글 문구를 다시 쓰고 표현을 확인한 뒤 해시태그를 만듭니다' : '다 만들어진 뒤에 쓸 수 있습니다'}
            onClick={() => setEditing(true)}
          >
            문구 고치기
          </button>
        </div>
        {photoReady && <p className="hint redo-hint">사진 다시 만들기는 지금 보고 있는 사진만 다시 만들어요 ({photoTime}).</p>}
        {canRedo && isMainPhoto && many && <p className="hint redo-hint">대표 사진은 다시 만들 수 없어요. 사진을 넘겨서 각도 사진을 다시 만들 수 있어요.</p>}
      </div>
    </article>
  )
}

// 사진 다시 만들기 버튼에 마우스를 올리면 나오는 설명
function photoTitle({ canRedo, canRedoPhoto, isMainPhoto, photoTime }) {
  if (!canRedoPhoto) return '지금 서버는 활용 예시 사진을 만들지 않습니다'
  if (isMainPhoto) return '대표 사진은 다시 만들어도 같은 사진이 나와서 다시 만들 수 없습니다'
  return canRedo ? `지금 보고 있는 사진을 다시 만듭니다 (${photoTime})` : '다 만들어진 뒤에 쓸 수 있습니다'
}

function SlideView({ slide, empty, dimmed }) {
  if (slide.pending) {
    return (
      <span className="slide-wait">
        <span className="spinner" aria-hidden="true" />
        {slide.label} 사진을 {slide.redo ? '다시 ' : ''}만드는 중입니다
      </span>
    )
  }
  if (slide.error) return <span className="slide-wait">{slide.label}: {slide.error}</span>
  if (!slide.url) return <span>{empty}</span>
  // key: 사진을 넘길 때 새 사진이 받아지기 전까지 이전 사진이 남아 보이지 않게 한다
  return <SlideImage key={slide.url} slide={slide} dimmed={dimmed} />
}

// 사진을 받는 동안에는 빈 회색 칸 대신 "불러오는 중" 표시를 보여 준다. 사진은 그 위에 겹쳐 그려진다.
function SlideImage({ slide, dimmed }) {
  const [state, setState] = useState('loading') // loading | loaded | failed
  return (
    <>
      {state === 'loading' && (
        <span className="slide-wait">
          <span className="spinner" aria-hidden="true" />
          사진을 불러오는 중입니다
        </span>
      )}
      {state === 'failed' && <span className="slide-wait">사진을 불러오지 못했습니다. 잠시 뒤 다시 넘겨 보세요.</span>}
      <img
        src={slide.url}
        alt={slide.label}
        className={dimmed ? 'dimmed' : undefined}
        style={state === 'failed' ? { display: 'none' } : undefined}
        onLoad={() => setState('loaded')}
        onError={() => setState('failed')}
      />
    </>
  )
}
