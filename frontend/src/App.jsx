import PortraitStudio from './pages/ad/PortraitStudio.jsx'
import DesktopApp from './desktop/DesktopApp.jsx'
import MobileApp from './mobile/MobileApp.jsx'
import { useApp } from './hooks/useApp.js'
import { useIsMobile } from './hooks/useIsMobile.js'

// 앱의 시작점. 동작(useApp)과 화면 틀을 잇기만 한다.
// 휴대폰이면 휴대폰 틀(MobileApp), 아니면 컴퓨터 틀(DesktopApp)을 고른다 (기준은 hooks/useIsMobile.js).
// 두 틀은 같은 app 값과 같은 동작(hooks/)을 쓰므로, 서버 연결과 저장은 다시 만들 필요가 없다.
export default function App() {
  if (window.location.pathname === '/portrait.html' || new URLSearchParams(window.location.search).get('studio') === 'portrait') {
    return <PortraitStudio close={() => window.location.assign('/')} />
  }
  return <MainApp />
}

function MainApp() {
  const app = useApp()
  const isMobile = useIsMobile()
  return isMobile ? <MobileApp app={app} /> : <DesktopApp app={app} />
}
