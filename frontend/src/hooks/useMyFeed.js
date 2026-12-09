import { useState } from 'react'

// 내 피드의 "동작": 크게 볼 게시글 열고 닫기, 피드 비우기. 화면 모양은 들어 있지 않다.
// 비우기 전에 묻는 것은 화면 몫이다 (컴퓨터는 확인 창, 휴대폰은 아래에서 올라오는 창처럼 다르게 물을 수 있다).
//   feed: 게시한 게시글 목록, onClearFeed(): 피드 비우기
export function useMyFeed({ feed = [], onClearFeed }) {
  const [openId, setOpenId] = useState(null)
  const opened = feed.find((post) => post.id === openId)

  function clear() {
    setOpenId(null)
    onClearFeed?.()
  }

  return { opened, open: (post) => setOpenId(post.id), close: () => setOpenId(null), clear }
}
