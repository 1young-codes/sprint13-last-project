import { useEffect, useMemo, useRef, useState } from 'react'
import { USE_SAMPLE } from '../api/postApi.js'
import { getStoreBios } from '../api/storeProfileApi.js'
import { downloadLogo, logoDataUrl } from '../storeLogo.js'
import { LOGO_STYLES, logoStyle } from '../storeProfile.js'

const PREVIEW_SIZE = 240 // 로고 미리보기 한 변(픽셀)

// 가게 설정 "결과"의 동작: 로고 모양 고르기와 내려받기, 소개글 후보 받기와 복사. 화면 모양은 들어 있지 않다.
//   store: 저장된 가게 정보, onSave(store): 저장하기
export function useStoreProfile({ store, onSave }) {
  const [bios, setBios] = useState([])
  const [bioState, setBioState] = useState('idle') // idle(아직 안 만듦) | loading | done | empty(만들지 못함)
  const [copied, setCopied] = useState('') // 방금 복사한 칸의 이름(예: '후보 1'). 그 칸에만 "복사했습니다"를 보여 준다
  const [copyFailed, setCopyFailed] = useState(false)
  const request = useRef(null)

  // 화면을 떠나면 기다리던 소개글 요청을 그만둔다
  useEffect(() => () => request.current?.abort(), [])

  const chosen = logoStyle(store.logoStyle).id
  const logos = useMemo(
    () => !USE_SAMPLE ? [] : LOGO_STYLES.map((style) => ({ id: style.id, label: style.label, url: logoDataUrl(store.name, style.id, PREVIEW_SIZE) })),
    [store.name],
  )

  function chooseLogo(id) {
    onSave({ ...store, logoStyle: id, logoPath: null })
  }

  function download() {
    downloadLogo(store.name, chosen)
  }

  async function makeBios() {
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    setBioState('loading')
    const list = await getStoreBios(store, { signal: controller.signal })
    if (controller.signal.aborted) return
    setBios(list)
    setBioState(list.length ? 'done' : 'empty')
    setCopied('') // 후보가 바뀌었으니 "복사했습니다" 표시를 지운다
  }

  // text: 복사할 글, key: 어느 칸의 복사 버튼인지
  async function copy(text, key) {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(key)
      setCopyFailed(false)
    } catch {
      // 주소가 https나 localhost가 아니면 브라우저가 복사를 막는다. 글을 길게 눌러 직접 복사하라고 알린다
      setCopied('')
      setCopyFailed(true)
    }
  }

  return { logos, chosen, chooseLogo, download, bios, bioState, makeBios, copied, copyFailed, copy }
}
