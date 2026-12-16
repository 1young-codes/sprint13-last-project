import { useState } from 'react'

// 가게 설정 칸의 "동작": 입력값, 바뀌었는지, 저장했는지. 화면 모양은 들어 있지 않다.
//   store: 저장된 가게 정보, onSave(store): 저장하기
export function useStoreForm({ store, onSave }) {
  const [name, setNameValue] = useState(store.name)
  const [bio, setBioValue] = useState(store.bio ?? '')
  const [category, setCategoryValue] = useState(store.category ?? '')
  const [mood, setMoodValue] = useState(store.mood ?? '')
  const [saved, setSaved] = useState(false)
  const trimmed = name.trim()
  const changed =
    trimmed !== store.name ||
    bio.trim() !== (store.bio ?? '') ||
    category.trim() !== (store.category ?? '') ||
    mood.trim() !== (store.mood ?? '')

  // 칸을 고치면 "저장했습니다"를 지운다
  function setName(value) {
    setNameValue(value)
    setSaved(false)
  }

  function setBio(value) {
    setBioValue(value)
    setSaved(false)
  }

  function setCategory(value) {
    setCategoryValue(value)
    setSaved(false)
  }

  function setMood(value) {
    setMoodValue(value)
    setSaved(false)
  }

  function save() {
    onSave({ ...store, logoPath: trimmed === store.name ? store.logoPath : null, name: trimmed, bio: bio.trim(), category: category.trim(), mood: mood.trim() })
    setSaved(true)
  }

  return {
    name, setName, bio, setBio, category, setCategory, mood, setMood,
    canSave: Boolean(trimmed) && changed,
    savedNote: saved && !changed,
    canNext: Boolean(store.name) && !changed, // 저장한 가게 이름이 있고 고치다 만 칸이 없을 때만 결과로 넘어간다
    save,
  }
}
