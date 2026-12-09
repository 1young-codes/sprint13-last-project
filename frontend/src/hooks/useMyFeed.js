import { useState } from 'react'

// 내 피드의 "동작": 크게 볼 게시글 열고 닫기, 광고 만들 게시글 고르기(#74), 피드 비우기. 화면 모양은 들어 있지 않다.
// 비우기 전에 묻는 것은 화면 몫이다 (컴퓨터는 확인 창, 휴대폰은 아래에서 올라오는 창처럼 다르게 물을 수 있다).
//   feed: 게시한 게시글 목록, onClearFeed(): 피드 비우기
export function useMyFeed({ feed = [], onClearFeed }) {
  const [openId, setOpenId] = useState(null)
  const opened = feed.find((post) => post.id === openId)
  const [adPost, setAdPost] = useState(null) // 광고를 만들 게시글. 있으면 광고 화면을 연다

  function clear() {
    setOpenId(null)
    onClearFeed?.()
  }

  // 광고 화면을 닫으면 보던 게시글 크게 보기로 돌아간다
  return {
    opened,
    open: (post) => setOpenId(post.id),
    close: () => setOpenId(null),
    clear,
    adPost,
    makeAd: (post) => setAdPost(post),
    closeAd: () => setAdPost(null),
  }
}
