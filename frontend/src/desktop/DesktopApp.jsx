import Start from '../pages/Start.jsx'
import AccountGuide from '../pages/AccountGuide.jsx'
import StoreSetup from '../pages/StoreSetup.jsx'
import CreatePost from '../pages/CreatePost.jsx'
import MyFeed from '../pages/MyFeed.jsx'
import AdStudio from '../pages/ad/AdStudio.jsx'
import { TABS } from '../hooks/useApp.js'

// 컴퓨터 화면의 틀: 위쪽 줄(이름, 탭, 계정)과 탭별 화면.
// 동작은 hooks/useApp.js가 맡고, 이 파일은 모양만 맡는다. 휴대폰 전용 화면은 이 파일 대신 다른 틀을 만들면 된다.
//   app: useApp()이 돌려준 값
const PAGES = { setup: StoreSetup, post: CreatePost, feed: MyFeed, ad: AdStudio }

export default function DesktopApp({ app }) {
  const { account, connecting, connect, disconnect, showGuide, setShowGuide, store, changeStore, storeName, feed, setFeed, clearFeed, current, setCurrent } = app

  // 계정을 연결하기 전: 시작하기 화면 또는 계정 만드는 방법 화면
  if (!account) {
    return (
      <div className="app">
        <header className="topbar">
          <span className="brand">우리 가게 SNS</span>
        </header>
        <main className="content">
          {showGuide ? (
            <AccountGuide onBack={() => setShowGuide(false)} />
          ) : (
            <Start onConnect={connect} onShowGuide={() => setShowGuide(true)} connecting={connecting} />
          )}
        </main>
      </div>
    )
  }

  // 계정을 연결한 뒤: 위쪽 탭과 탭별 화면
  const Page = PAGES[current]

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">우리 가게 SNS</span>
        <nav className="tabs">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={tab.id === current ? 'tab active' : 'tab'}
              aria-current={tab.id === current ? 'page' : undefined}
              onClick={() => setCurrent(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
        <span className="account">
          @{account.username}
          {account.isSample && <span className="sample-tag">예시</span>}
          <button type="button" className="link" onClick={disconnect}>
            연결 끊기
          </button>
        </span>
      </header>
      <main className="content">
        <Page
          store={store}
          onSave={changeStore}
          storeName={storeName}
          storeBio={store.bio}
          feed={feed}
          onPublished={setFeed}
          onClearFeed={clearFeed}
          onGoTo={setCurrent}
        />
      </main>
    </div>
  )
}
