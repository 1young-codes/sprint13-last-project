// 활용 예시 추천 후보. 누르면 칸에 들어가고, 다시 누르면 빠진다. 후보가 없으면 아무것도 보이지 않는다.
// 추천 이유(#44)가 있으면 후보마다 한 줄씩 옆에 보여 주고, 하나도 없으면 예전처럼 버튼만 한 줄로 놓는다.
export default function UsageSuggestions({ suggestions, suggesting, picked, onPick }) {
  // 추천은 15초쯤 걸려서, 추천이 뜰 자리에 돌아가는 표시와 함께 눈에 띄게 알린다 (작은 회색 글씨는 시연에서 잘 안 보였다)
  if (suggesting) {
    return (
      <p className="suggest-wait" role="status">
        <span className="spinner" aria-hidden="true" />
        추천 활용 예시를 만들고 있어요 (15초쯤 걸려요). 기다리지 않고 바로 써도 됩니다.
      </p>
    )
  }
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
