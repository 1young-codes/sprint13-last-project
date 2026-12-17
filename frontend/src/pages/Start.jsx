import { USE_SAMPLE } from '../api/postApi.js'

// 시작하기: 인스타그램 비즈니스 계정이 있으면 연결하고, 없으면 만드는 방법을 안내한다.
export default function Start({ onConnect, onShowGuide, connecting }) {
  return (
    <section className="page narrow">
      <p className="eyebrow">시작하기</p>
      <h1 className="big">인스타그램 비즈니스 계정이 필요합니다</h1>
      <p className="lead large">
        사진과 상품 정보를 입력하면 인스타그램에 올릴 게시글을 만듭니다.
      </p>

      <div className="card choice">
        <h2>비즈니스 계정이 있어요</h2>
        <button type="button" className="primary wide" onClick={onConnect} disabled={connecting}>
          {connecting ? '연결하는 중…' : '인스타그램 계정 연결하기'}
        </button>
        <p className="note">
          <span aria-hidden="true">🔒</span>
          {USE_SAMPLE ? '예시 화면에서는 실제로 게시되지 않습니다.' : '게시 버튼을 누르면 팀 시연용 인스타그램 계정에 실제로 올라갑니다.'} 개인 계정의 아이디와 비밀번호는 받지 않습니다.
        </p>
      </div>

      <div className="card choice">
        <h2>아직 비즈니스 계정이 없어요</h2>
        <p>계정 만들기부터 비즈니스 계정으로 바꾸기까지, 화면 사진과 함께 순서대로 안내합니다.</p>
        <button type="button" className="outline" onClick={onShowGuide}>
          계정 만드는 방법 보기
        </button>
        <p className="hint">계정을 만든 뒤 이 화면으로 돌아와 연결하면 됩니다.</p>
      </div>
    </section>
  )
}
