import { USE_SAMPLE } from './postApi.js'

// 인스타그램 계정 연결.
// 실제 연결(인스타그램 공식 로그인 화면으로 이동)은 팀 결정 전이라 지금은 연결된 척만 한다.
// 실제 연결을 붙이면 이 파일만 바꾼다. 이 서비스는 아이디와 비밀번호를 받거나 저장하지 않는다.
//
// 계정 이름 (AD-96): 서버는 사장님마다 로그인을 받지 않고 팀 시연용 계정 하나에 게시한다.
// 그래서 서버에 연결된 화면은 그 계정 이름을 '예시' 표시 없이 보여 준다. 실제로 올라가는 곳과 같게.
// 계정을 바꾸면 frontend/.env.local의 VITE_INSTAGRAM_USERNAME만 고친다 (없으면 part4team1).
// 서버 없이 도는 예시 결과에서는 실제로 올리지 않으므로 지금처럼 예시 계정과 '예시' 표시를 보여 준다.

const STORAGE_KEY = 'store-sns.account'
const TEAM_USERNAME = (import.meta.env.VITE_INSTAGRAM_USERNAME || 'part4team1').trim().replace(/^@/, '')

// 지금 화면이 보여 줄 계정. 예시 결과인지 서버에 연결됐는지로 정한다.
function currentAccount() {
  return USE_SAMPLE ? { username: 'our_store_sample', isSample: true } : { username: TEAM_USERNAME, isSample: false }
}

// 연결했다는 사실만 기억하고, 계정 이름은 열 때마다 다시 정한다.
// 예전에 저장된 예시 계정(our_store_sample)이 서버에 연결한 뒤에도 남아 보이지 않게.
export function loadAccount() {
  try {
    return localStorage.getItem(STORAGE_KEY) ? currentAccount() : null
  } catch {
    return null
  }
}

export async function connectInstagram() {
  const account = currentAccount()
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(account))
  } catch {
    // 저장이 안 되는 브라우저(사생활 보호 모드 등)에서도 이번 방문 동안은 쓸 수 있다.
  }
  return account
}

export function disconnectInstagram() {
  try {
    localStorage.removeItem(STORAGE_KEY)
  } catch {
    // 지울 것이 없으면 그대로 둔다.
  }
}
