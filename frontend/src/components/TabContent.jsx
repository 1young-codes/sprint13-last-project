import StoreSetup from '../pages/StoreSetup.jsx'
import CreatePost from '../pages/CreatePost.jsx'
import MyFeed from '../pages/MyFeed.jsx'
import AdStudio from '../pages/ad/AdStudio.jsx'

export default function TabContent({ app }) {
  const { current, store, changeStore, storeName, feed, setFeed, clearFeed, setCurrent } = app
  return (
    <>
      {/* 다른 탭에서도 사진과 작업 번호를 유지하고 같은 작업의 완료 여부를 계속 확인한다. */}
      <div hidden={current !== 'post'}>
        <CreatePost storeName={storeName} storeBio={store.bio} feed={feed} onPublished={setFeed} onGoTo={setCurrent} />
      </div>
      {current === 'setup' && <StoreSetup store={store} onSave={changeStore} />}
      {current === 'feed' && (
        <MyFeed storeName={storeName} storeBio={store.bio} feed={feed} onClearFeed={clearFeed} onGoTo={setCurrent} />
      )}
      {current === 'ad' && <AdStudio />}
    </>
  )
}
