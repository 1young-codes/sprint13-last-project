import { useState } from 'react'

// 가게 설정 칸의 "동작": 입력값, 바뀌었는지, 저장했는지. 화면 모양은 들어 있지 않다.
//   store: 저장된 가게 정보, onSave(store): 저장하기
const DEFAULT_OPTIONS = { logo_type: 'symbol_only', colors: '', avoid: '' }

export function useStoreForm({ store, onSave }) {
  const [name, setNameValue] = useState(store.name)
  const [bio, setBioValue] = useState(store.bio ?? '')
  const [category, setCategoryValue] = useState(store.category ?? '')
  const [mood, setMoodValue] = useState(store.mood ?? '')
  const [options, setOptions] = useState(store.logoOptions ?? DEFAULT_OPTIONS)
  function setOption(event) {
    const { name, value } = event.target
    setOptions(prev => ({ ...prev, [name]: value }))
    setSaved(false)
  }

  const [saved, setSaved] = useState(false)
  const trimmed = name.trim()
  const changed =
    Object.keys(options).some(key => options[key] !== (store.logoOptions ?? DEFAULT_OPTIONS)[key]) ||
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
    const next = {
      ...store, name: trimmed, bio: bio.trim(), category: category.trim(), mood: mood.trim(),
      logoOptions: options, logoPath: trimmed === store.name ? store.logoPath : null,
    }
    onSave(next)
    setSaved(true)
    return next
  }

  return {
    name, setName, bio, setBio, category, setCategory, mood, setMood,
    canSave: Boolean(trimmed) && changed,
    savedNote: saved && !changed,
    options, setOption,
    save,
  }
}
