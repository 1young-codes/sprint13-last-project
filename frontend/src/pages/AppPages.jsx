import { useState } from 'react'
import StoreSetup from './StoreSetup.jsx'
import CreatePost from './CreatePost.jsx'
import MyFeed from './MyFeed.jsx'
import AdStudio from './ad/AdStudio.jsx'

// 작성 중인 탭은 숨겨서 입력값과 진행 중인 작업을 유지한다. 광고 목록은 처음 열 때만 요청한다.
export default function AppPages({ app }) {
  const { current, store, storeName, feed, changeStore, setFeed, clearFeed, setCurrent } = app
  const [visited, setVisited] = useState([current])
  if (!visited.includes(current)) setVisited([...visited, current])

  return (
    <>
      {visited.includes('setup') && <div hidden={current !== 'setup'}>
        <StoreSetup store={store} onSave={changeStore} />
      </div>}
      {visited.includes('post') && <div hidden={current !== 'post'}>
        <CreatePost storeName={storeName} storeBio={store.bio} feed={feed} onPublished={setFeed} onGoTo={setCurrent} />
      </div>}
      {visited.includes('ad') && <div hidden={current !== 'ad'}><AdStudio /></div>}
      {current === 'feed' && <MyFeed storeName={storeName} storeBio={store.bio} feed={feed} onClearFeed={clearFeed} onGoTo={setCurrent} />}
    </>
  )
}
