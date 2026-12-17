import { createContext, useState } from 'react'
import { connectInstagram, disconnectInstagram, loadAccount } from '../api/authApi.js'
import { loadStore, saveStore } from '../api/storeApi.js'
import { clearFeed, loadFeed } from '../api/feedApi.js'

// 앱 전체의 "동작"만 모은 곳: 계정 연결, 가게 정보, 내 피드, 지금 열린 탭. 화면 모양은 들어 있지 않다.
// 컴퓨터 화면(desktop/DesktopApp.jsx)과 나중에 만들 휴대폰 전용 화면이 이것을 같이 쓴다.

// 계정을 연결한 뒤 보이는 탭 4개. 순서대로 보여준다. 탭마다 어떤 화면을 띄울지는 각 화면 틀이 정한다.
export const TABS = [
  { id: 'setup', label: '가게 설정' },
  { id: 'post', label: '게시글 만들기' },
  { id: 'feed', label: '내 피드' },
  { id: 'ad', label: '광고 만들기' }, // 레이어 광고 만들기·고치기 (#74, 계약 #80 안건 1)
]

// 지금 열린 탭을 이 브라우저 창에 적어 둔다. 새로고침해도 보던 탭이 그대로 열린다 (12/9: 광고 탭에서 새로고침하면 게시글 만들기로 돌아갔다).
const TAB_KEY = 'store-sns.tab'

function loadTab() {
  try {
    const saved = sessionStorage.getItem(TAB_KEY)
    return TABS.some((tab) => tab.id === saved) ? saved : 'post'
  } catch {
    return 'post'
  }
}

function saveTab(id) {
  try {
    sessionStorage.setItem(TAB_KEY, id)
  } catch {
    // 저장이 안 되는 브라우저: 새로고침하면 게시글 만들기부터 보인다
  }
}

export const StoreContext = createContext(null)

export function useApp() {
  const [account, setAccount] = useState(loadAccount) // 연결된 인스타그램 계정 (없으면 null)
  const [showGuide, setShowGuide] = useState(false) // 계정 만드는 방법 화면을 보고 있는지
  const [connecting, setConnecting] = useState(false)
  const [store, setStore] = useState(loadStore) // 가게 정보 (가게 이름 등)
  const [feed, setFeed] = useState(loadFeed) // 게시한 게시글 목록 (최신이 앞)
  const [current, setCurrentTab] = useState(loadTab)

  function setCurrent(id) {
    saveTab(id)
    setCurrentTab(id)
  }

  async function connect() {
    setConnecting(true)
    const connected = await connectInstagram()
    setConnecting(false)
    setAccount(connected)
    setShowGuide(false)
    // 가게 이름을 아직 안 넣었으면 가게 설정부터 보여준다.
    setCurrent(store.name ? 'post' : 'setup')
  }

  function changeStore(next) {
    setStore(saveStore(next))
  }

  function disconnect() {
    disconnectInstagram()
    setAccount(null)
  }

  return {
    account,
    connecting,
    connect,
    disconnect,
    showGuide,
    setShowGuide,
    store,
    changeStore,
    // 게시글 위쪽에 나오는 이름. 가게 이름을 안 넣었으면 인스타그램 계정 이름을 쓴다.
    storeName: store.name || account?.username || '',
    feed,
    setFeed,
    clearFeed: () => setFeed(clearFeed()),
    current,
    setCurrent,
  }
}
