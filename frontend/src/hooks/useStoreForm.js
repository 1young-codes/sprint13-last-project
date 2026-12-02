import { useState } from 'react'

// 가게 설정 칸의 "동작": 입력값, 바뀌었는지, 저장했는지. 화면 모양은 들어 있지 않다.
//   store: 저장된 가게 정보, onSave(store): 저장하기
export function useStoreForm({ store, onSave }) {
  const [name, setNameValue] = useState(store.name)
  const [bio, setBioValue] = useState(store.bio ?? '')
  const [saved, setSaved] = useState(false)
  const trimmed = name.trim()
  const changed = trimmed !== store.name || bio.trim() !== (store.bio ?? '')

  // 칸을 고치면 "저장했습니다"를 지운다
  function setName(value) {
    setNameValue(value)
    setSaved(false)
  }

  function setBio(value) {
    setBioValue(value)
    setSaved(false)
  }

  function save() {
    onSave({ ...store, name: trimmed, bio: bio.trim() })
    setSaved(true)
  }

  return { name, setName, bio, setBio, canSave: Boolean(trimmed) && changed, savedNote: saved && !changed, save }
}
