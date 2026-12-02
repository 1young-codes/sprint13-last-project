import DesktopApp from './desktop/DesktopApp.jsx'
import { useApp } from './hooks/useApp.js'

// 앱의 시작점. 동작(useApp)과 화면 틀을 잇기만 한다.
// 휴대폰 전용 화면을 만들게 되면 여기서 화면 폭을 보고 DesktopApp 대신 MobileApp을 고르면 된다.
// 두 틀은 같은 app 값과 같은 동작(hooks/)을 쓰므로, 서버 연결과 저장은 다시 만들 필요가 없다.
export default function App() {
  const app = useApp()
  return <DesktopApp app={app} />
}
