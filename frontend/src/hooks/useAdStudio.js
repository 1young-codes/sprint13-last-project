import { useEffect, useRef, useState } from 'react'
import { applyAdEdit, createAd, getAd, getAdEdit, planAdEdit } from '../api/adApi.js'
import { POLL_MS } from '../api/postApi.js'
import { MAX_REQUEST, NEED_DETAIL, NOTHING_TO_EDIT, isFinished, readPlan } from '../adEdit.js'

// 광고 화면의 "동작"만 모은 곳. 화면 모양은 들어 있지 않다.
// 단계(phase):
//   creating: 게시글로 광고를 만드는 중
//   ready: 광고가 보이고 수정 요청을 적을 수 있음
//   planning: 요청을 해석하는 중 (5~10초)
//   confirm: 해석 결과를 보여 주고 "이대로 고치기"를 기다림
//   applying: 고치는 중
//   failed: 광고를 만들지 못함
//   post: 광고를 만들 내 피드 게시글
const OFFLINE_LIMIT = 3 // 상태를 묻다가 연결이 이만큼 연달아 끊기면 실패로 본다

export function useAdStudio({ post }) {
  const [phase, setPhase] = useState('creating')
  const [ad, setAd] = useState(null) // { adId, imageUrl, version }
  const [job, setJob] = useState(null) // 지금 묻고 있는 작업 { kind: 'create' | 'edit', id, planId, status, queue_position, startedAt }
  const [request, setRequest] = useState('')
  const [plan, setPlan] = useState(null) // readPlan() 값
  const [notice, setNotice] = useState('') // 다시 적어 달라는 안내 (빨간 글씨 아님)
  const [error, setError] = useState('') // 실패 문장
  const [notes, setNotes] = useState([]) // 고친 뒤 서버가 준 알림
  const offline = useRef(0)
  const started = useRef(false)

  // 처음 열면 광고를 만든다 (개발 모드에서 효과가 두 번 불려도 한 번만)
  useEffect(() => {
    if (started.current) return
    started.current = true
    createAd(post).then((result) => {
      if (!result.ok) {
        setError(result.message)
        setPhase('failed')
        return
      }
      setJob({ kind: 'create', id: result.adId, status: 'queued', startedAt: Date.now() })
    })
  }, [post])

  // 만드는 중이거나 고치는 중이면 일정 간격으로 상태를 묻는다
  useEffect(() => {
    if (!job || isFinished(job)) return undefined
    const timer = setTimeout(async () => {
      const next = job.kind === 'create' ? await getAd(job.id) : await getAdEdit(job.id, job.planId)
      if (next.status === 'offline') {
        offline.current += 1
        if (offline.current < OFFLINE_LIMIT) {
          setJob((current) => (current === job ? { ...job } : current)) // 같은 작업을 한 번 더 묻는다
          return
        }
      }
      offline.current = 0
      const status = next.status === 'offline' ? 'failed' : next.status
      // 답을 기다리는 동안 작업이 바뀌었으면 덮지 않는다
      setJob((current) => (current?.id !== job.id || current?.planId !== job.planId ? current : { ...current, ...next, status }))
      if (status === 'done') finish(job, next)
      if (status === 'failed') fail(job, next.error)
    }, POLL_MS)
    return () => clearTimeout(timer)
  }, [job])

  function finish(doneJob, result) {
    setAd({ adId: doneJob.id, imageUrl: result.image_url, version: result.version ?? 'original' })
    if (doneJob.kind === 'edit') {
      setNotes(Array.isArray(result.notes) ? result.notes : [])
      setRequest('')
      setPlan(null)
    }
    setPhase('ready')
  }

  function fail(failedJob, message) {
    if (failedJob.kind === 'create') {
      setError(message || '광고를 만들지 못했습니다.')
      setPhase('failed')
      return
    }
    // 고치기가 실패하면 광고는 그대로다 (문서). 적은 요청도 남겨 둔다
    setError(message || '광고를 고치지 못했습니다. 다시 시도해 주세요.')
    setPhase('ready')
  }

  // 수정 요청을 보내 해석을 받는다
  async function sendRequest() {
    const text = request.trim()
    if (!text || !ad || phase !== 'ready') return
    setNotice('')
    setError('')
    setNotes([])
    setPhase('planning')
    const result = await planAdEdit(ad.adId, text)
    if (!result.ok) {
      setError(result.message)
      setPhase('ready')
      return
    }
    const read = readPlan(result.body)
    // 되묻기 화면은 나중에 하고, 지금은 다시 적게 한다 (원영님 12/9)
    if (read.needsDetail || read.empty || !read.planId) {
      setNotice(read.needsDetail ? NEED_DETAIL : NOTHING_TO_EDIT)
      setPhase('ready')
      return
    }
    setPlan(read)
    setPhase('confirm')
  }

  // 해석 결과를 확인하고 고치기를 시작한다
  async function applyPlan() {
    if (!plan || !ad || phase !== 'confirm') return
    const result = await applyAdEdit(ad.adId, plan.planId)
    if (!result.ok) {
      setError(result.message)
      setPlan(null)
      setPhase('ready')
      return
    }
    setJob({ kind: 'edit', id: ad.adId, planId: plan.planId, status: 'queued', startedAt: Date.now() })
    setPhase('applying')
  }

  // 해석 결과가 마음에 안 들면 다시 적는다 (적은 글은 남긴다)
  function rewrite() {
    setPlan(null)
    setPhase('ready')
  }

  function changeRequest(text) {
    setRequest(text.slice(0, MAX_REQUEST))
    setNotice('')
  }

  return {
    phase,
    ad,
    job,
    request,
    changeRequest,
    plan,
    notice,
    error,
    notes,
    sendRequest,
    applyPlan,
    rewrite,
  }
}
