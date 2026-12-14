import { hasUsage, usageKey } from '../postForm.js'

// 활용 예시 추천 후보. 직접 입력과 별개로 누르면 선택되고, 다시 누르면 해제된다.
// 추천 이유(#44)가 있으면 후보마다 한 줄씩 옆에 보여 주고, 하나도 없으면 예전처럼 버튼만 한 줄로 놓는다.
export default function UsageSuggestions({ suggestions, suggesting, picked, onPick }) {
  const options = [
    ...suggestions,
    ...picked.filter((name) => !suggestions.some((item) => usageKey(item.name) === usageKey(name))).map((name) => ({ name })),
  ]
  const loading = suggesting && (
    <p className="suggest-wait" role="status">
      <span className="spinner" aria-hidden="true" />
      추천 활용 예시를 만들고 있어요 (15초쯤 걸려요). 기다리지 않고 바로 써도 됩니다.
    </p>
  )
  if (options.length === 0) return loading || null
  const withReasons = options.some((item) => item.reason)
  const chip = (item) => {
    const selected = hasUsage(picked, item.name)
    return (
      <button
        key={item.name}
        type="button"
        className={selected ? 'chip on' : 'chip'}
        aria-pressed={selected}
        onClick={() => onPick(item.name)}
      >
        {selected ? '✓ ' : '+ '}
        {item.name}
      </button>
    )
  }
  if (!withReasons) {
    return (
      <div className="suggest">
        {loading}
        <span className="hint">활용 예시 선택</span>
        <div className="chips">{options.map(chip)}</div>
      </div>
    )
  }
  return (
    <div className="suggest reasons">
      {loading}
      <span className="hint">활용 예시 선택</span>
      <ul className="suggest-list">
        {options.map((item) => (
          <li key={item.name}>
            {chip(item)}
            {item.reason && <span className="suggest-reason">{item.reason}</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}
