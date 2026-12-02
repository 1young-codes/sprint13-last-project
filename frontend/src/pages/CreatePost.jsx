import Stepper from '../components/Stepper.jsx'
import { useCreatePost } from '../hooks/useCreatePost.js'
import InputStep from './createPost/InputStep.jsx'
import ResultStep from './createPost/ResultStep.jsx'
import PublishedStep from './createPost/PublishedStep.jsx'

// 게시글 만들기 (매번): ① 입력 → ② 결과 → ③ 게시
// 이 파일은 컴퓨터 화면의 "모양"만 맡고, 단계별 모양은 createPost/ 폴더에 있다. 입력 검사, 상태 묻기, 사진 빼기 같은 동작은
// hooks/useCreatePost.js에 있어서, 휴대폰 전용 화면을 만들어도 그대로 쓸 수 있다.
//   storeName: 게시글 위쪽과 가게 프로필에 나오는 이름 (가게 설정에서 넣는다)
//   storeBio: 가게 프로필의 한 줄 소개, feed: 게시한 게시글 목록, onPublished(feed): 게시해서 피드가 바뀌었을 때, onGoTo(tab): 다른 탭으로
export default function CreatePost({ storeName, storeBio, feed = [], onPublished, onGoTo }) {
  const post = useCreatePost({ onPublished })
  const { step, job, excluded, toggleSlide, backToInput, publishing, publishError, publish, lockedSlides, published, restart, redoing, redoError, redoPhoto, rewriteCaption, reviseCaptions } = post

  return (
    <section className="page">
      <Stepper steps={['입력', '결과', '게시']} current={step} />

      {step === 0 && <InputStep post={post} />}

      {step === 1 && (
        <ResultStep
          job={job}
          storeName={storeName}
          excluded={excluded}
          onToggle={toggleSlide}
          onBack={backToInput}
          publishing={publishing}
          publishError={publishError}
          lockedSlides={lockedSlides}
          onPublish={publish}
          redoing={redoing}
          redoError={redoError}
          onRedoPhoto={redoPhoto}
          onRewrite={rewriteCaption}
          onRevise={reviseCaptions}
        />
      )}

      {step === 2 && job?.status === 'ready' && (
        <PublishedStep storeName={storeName} storeBio={storeBio} feed={feed} published={published} onMore={restart} onGoTo={onGoTo} />
      )}
    </section>
  )
}
