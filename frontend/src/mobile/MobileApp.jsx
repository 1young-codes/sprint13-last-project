import Start from '../pages/Start.jsx'
import AccountGuide from '../pages/AccountGuide.jsx'
import StoreSetup from '../pages/StoreSetup.jsx'
import CreatePost from '../pages/CreatePost.jsx'
import MyFeed from '../pages/MyFeed.jsx'
import AdStudio from '../pages/ad/AdStudio.jsx'
import { TABS } from '../hooks/useApp.js'

// 휴대폰 화면의 틀: 위쪽은 가게 이름과 계정만 짧게, 탭은 엄지로 누르기 쉬운 아래쪽에 둔다.
// 동작은 컴퓨터 화면(desktop/DesktopApp.jsx)과 같은 hooks/useApp.js를 쓰고, 탭별 화면(pages/)도 지금은 그대로 쓴다.
// 탭별 화면을 휴대폰에 맞게 따로 그릴 때는 PAGES의 화면만 바꾸면 된다.
//   app: useApp()이 돌려준 값
const PAGES = { setup: StoreSetup, post: CreatePost, feed: MyFeed, ad: AdStudio }

// 아래쪽 탭 이름 (화면이 좁아 짧게)
const SHORT_LABELS = { setup: '가게', post: '만들기', feed: '내 피드', ad: '광고' }

function TabIcon({ id }) {
  const common = { width: 24, height: 24, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true }
  if (id === 'setup') {
    return (
      <svg {...common}>
        <path d="M4 10l1.5-5h13L20 10" />
        <path d="M4 10a2.7 2.7 0 0 0 5.3 0 2.7 2.7 0 0 0 5.4 0 2.7 2.7 0 0 0 5.3 0" />
        <path d="M5.5 12.5V20h13v-7.5" />
        <path d="M10 20v-4h4v4" />
      </svg>
    )
  }
  if (id === 'post') {
    return (
      <svg {...common}>
        <rect x="3.5" y="3.5" width="17" height="17" rx="4" />
        <path d="M12 8v8M8 12h8" />
      </svg>
    )
  }
  if (id === 'ad') {
    // 확성기: 광고
    return (
      <svg {...common}>
        <path d="M4 10v4a1 1 0 0 0 1 1h2l5 4V5L7 9H5a1 1 0 0 0-1 1z" />
        <path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a7.5 7.5 0 0 1 0 11" />
      </svg>
    )
  }
  return (
    <svg {...common}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.5" />
    </svg>
  )
}

export default function MobileApp({ app }) {
  const { account, connecting, connect, disconnect, showGuide, setShowGuide, store, changeStore, storeName, feed, setFeed, clearFeed, current, setCurrent } = app

  // 계정을 연결하기 전: 시작하기 화면 또는 계정 만드는 방법 화면 (아래쪽 탭 없음)
  if (!account) {
    return (
      <div className="app m-app">
        <header className="m-topbar">
          <span className="brand">우리 가게 SNS</span>
        </header>
        <main className="content m-content">
          {showGuide ? (
            <AccountGuide onBack={() => setShowGuide(false)} />
          ) : (
            <Start onConnect={connect} onShowGuide={() => setShowGuide(true)} connecting={connecting} />
          )}
        </main>
      </div>
    )
  }

  const Page = PAGES[current]

  return (
    <div className="app m-app with-tabs">
      {/* 화면이 좁아서 서비스 이름은 빼고, 연결한 계정과 연결 끊기만 둔다 */}
      <header className="m-topbar">
        <span className="brand">
          @{account.username}
          {account.isSample && <span className="sample-tag">예시</span>}
        </span>
        <button type="button" className="link m-disconnect" onClick={disconnect}>
          연결 끊기
        </button>
      </header>
      <main className="content m-content">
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
      <nav className="m-tabs" aria-label="탭">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={tab.id === current ? 'm-tab active' : 'm-tab'}
            aria-current={tab.id === current ? 'page' : undefined}
            aria-label={tab.label}
            onClick={() => setCurrent(tab.id)}
          >
            <TabIcon id={tab.id} />
            <span>{SHORT_LABELS[tab.id] ?? tab.label}</span>
          </button>
        ))}
      </nav>
    </div>
  )
}
