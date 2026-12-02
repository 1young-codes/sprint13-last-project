// 활용 예시 추천 후보. 누르면 칸에 들어가고, 다시 누르면 빠진다. 후보가 없으면 아무것도 보이지 않는다.
// 추천 이유(#44)가 있으면 후보마다 한 줄씩 옆에 보여 주고, 하나도 없으면 예전처럼 버튼만 한 줄로 놓는다.
export default function UsageSuggestions({ suggestions, suggesting, picked, onPick }) {
  if (suggesting) return <p className="hint suggest">어울리는 활용 예시를 찾는 중입니다…</p>
  if (suggestions.length === 0) return null
  const withReasons = suggestions.some((item) => item.reason)
  const chip = (item) => (
    <button
      key={item.name}
      type="button"
      className={picked.includes(item.name) ? 'chip on' : 'chip'}
      aria-pressed={picked.includes(item.name)}
      onClick={() => onPick(item.name)}
    >
      {picked.includes(item.name) ? '✓ ' : '+ '}
      {item.name}
    </button>
  )
  if (!withReasons) {
    return (
      <div className="suggest">
        <span className="hint">추천</span>
        <div className="chips">{suggestions.map(chip)}</div>
      </div>
    )
  }
  return (
    <div className="suggest reasons">
      <span className="hint">추천 (누르면 칸에 들어갑니다)</span>
      <ul className="suggest-list">
        {suggestions.map((item) => (
          <li key={item.name}>
            {chip(item)}
            {item.reason && <span className="suggest-reason">{item.reason}</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}
