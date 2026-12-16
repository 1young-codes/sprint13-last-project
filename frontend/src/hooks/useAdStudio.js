import { useEffect, useRef, useState } from 'react'
import {
  CONNECTION_MESSAGE,
  advanceAd,
  answerAdEdit,
  applyAdEdit,
  cancelAd,
  createAd,
  getAd,
  getAdEditStatus,
  getAdVersions,
  listAds,
  loadLastAdId,
  planAdEdit,
  revertAdVersion,
  saveLastAdId,
  startedAt,
} from '../api/adApi.js'
import { POLL_MS } from '../api/postApi.js'
import {
  EDIT_FAILED,
  MAX_REQUEST,
  NOTHING_TO_EDIT,
  PLAN_LOST,
  SERVER_RESTARTED,
  checkAdForm,
  isCreating,
  isEditing,
  readPlan,
} from '../adEdit.js'

// 광고 탭의 "동작"만 모은 곳 (컴퓨터·휴대폰 공용). 화면 모양은 들어 있지 않다. 계약 문서(#80) 3-3장.
//
// 보이는 화면(view):
//   list: 다 만든 광고 목록과 "새 광고 만들기"
//   form: 사진과 상품 정보를 넣는 칸
//   studio: 광고 하나. 만드는 중(그만두기) → 다 되면 버전·내려받기·말로 고치기
//
// 고치기 단계(editPhase): idle(적는 중) → planning(해석 중) → planned(확인 또는 되물음) → answering(답 해석 중) → starting(실행 요청 중)
// 실행한 뒤에는 edit에 진행 상태를 담고 끝날 때까지 묻는다.
//
// 새로고침: 지금 보는 광고 번호를 브라우저에 적어 두고, 다시 열면 그 광고부터 이어서 묻는다.
// 고치는 중이었으면 광고 상태의 editing_plan_id로 이어서 묻는다.

const OFFLINE_LIMIT = 3 // 상태를 묻다가 연결이 이만큼 연달아 끊기면 실패로 본다
const EMPTY_FORM = { productName: '', unit: '', price: '', usageExample: '', notes: '', idea: '', designs: 2, ratio: '1:1' }

export function useAdStudio() {
  const [view, setView] = useState('list')
  const [ads, setAds] = useState(null) // 목록. null이면 불러오는 중
  const [listNotice, setListNotice] = useState('') // 목록 위 안내 (예: 서버가 다시 켜져 광고를 못 찾음)
  const [pendingAdId, setPendingAdId] = useState(null) // 만드는 중에 목록으로 나온 광고 (목록에는 아직 안 나온다)

  const [form, setForm] = useState(EMPTY_FORM)
  const [photo, setPhoto] = useState(null) // { file, url } url은 미리보기 주소
  const [submitting, setSubmitting] = useState(false)
  const [formError, setFormError] = useState('')

  const [adId, setAdId] = useState(null)
  const [ad, setAd] = useState(null) // GET /ads/{ad_id} 응답
  const [createStartedAt, setCreateStartedAt] = useState(null)
  const [versions, setVersions] = useState(null) // { current, versions }

  const [request, setRequest] = useState('')
  const [editPhase, setEditPhase] = useState('idle')
  const [plan, setPlan] = useState(null) // readPlan() 값
  const [answers, setAnswers] = useState([]) // 되물음마다 고른 branch
  const [edit, setEdit] = useState(null) // 실행 중인 고치기 { planId, status, queue_position, startedAt, fast }
  const [notice, setNotice] = useState('') // 다시 적어 달라는 안내 (잘못이 아니라 주황색)
  const [error, setError] = useState('')
  const [notes, setNotes] = useState([]) // 고친 뒤 서버가 준 알림

  const openId = useRef(null) // 지금 열린 광고. 답을 기다리는 사이 다른 광고로 바뀌면 덮지 않는다
  const offline = useRef(0)
  const started = useRef(false)

  // ---- 처음 열 때: 보던 광고가 있으면 이어서, 없으면 목록 ----
  useEffect(() => {
    if (started.current) return
    started.current = true
    const last = loadLastAdId()
    if (last) openAd(last, { resumed: true })
    else refreshList({ openFormIfEmpty: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- 처음 한 번만 연다
  }, [])

  // ---- 만드는 중이면 상태를 묻는다 ----
  useEffect(() => {
    if (!adId || !isCreating(ad?.status)) return undefined
    const timer = setTimeout(async () => {
      const result = await getAd(adId)
      if (openId.current !== adId) return
      if (result.offline && ++offline.current < OFFLINE_LIMIT) {
        setAd((current) => ({ ...current })) // 한 번 더 묻는다
        return
      }
      offline.current = 0
      if (!result.ok) {
        if (result.status === 404) saveLastAdId(null)
        setAd((current) => ({ ...current, status: 'failed', message: result.status === 404 ? SERVER_RESTARTED : result.message }))
        return
      }
      setAd(result.body)
      if (result.body.status === 'ready') loadVersions(adId)
      if (result.body.status === 'cancelled') saveLastAdId(null)
    }, POLL_MS)
    return () => clearTimeout(timer)
  }, [adId, ad])

  // ---- 고치는 중이면 상태를 묻는다 ----
  useEffect(() => {
    if (!adId || !edit || !isEditing(edit.status)) return undefined
    const timer = setTimeout(async () => {
      const result = await getAdEditStatus(adId, edit.planId)
      if (openId.current !== adId) return
      if (result.offline && ++offline.current < OFFLINE_LIMIT) {
        setEdit((current) => (current?.planId === edit.planId ? { ...current } : current))
        return
      }
      offline.current = 0
      if (!result.ok) {
        // 서버가 다시 켜져 계획이 사라졌다: 광고는 최신 버전 그대로 두고 다시 적게 한다
        setEdit(null)
        setError(result.status === 404 ? PLAN_LOST : result.message || CONNECTION_MESSAGE)
        refreshAd(adId)
        return
      }
      const body = result.body
      if (body.status === 'done') {
        setEdit(null)
        setNotes(Array.isArray(body.notes) ? body.notes : [])
        setRequest('')
        setPlan(null)
        setAd((current) => ({ ...current, current: body.version, image_url: body.image_url, editing_plan_id: null }))
        loadVersions(adId)
        return
      }
      if (body.status === 'failed') {
        // 고치기가 실패하면 광고는 그대로다. 적은 요청도 남겨 둔다
        setEdit(null)
        setPlan(null)
        setError(body.error || EDIT_FAILED)
        return
      }
      const fast = edit.fast ?? (Array.isArray(body.steps) ? readPlan(body).fast : null)
      setEdit((current) => (current?.planId === edit.planId ? { ...current, status: body.status, queue_position: body.queue_position, fast } : current))
    }, POLL_MS)
    return () => clearTimeout(timer)
  }, [adId, edit])

  // ---- 목록 ----

  async function refreshList({ openFormIfEmpty = false } = {}) {
    setAds(null)
    const result = await listAds()
    const list = result.ok ? result.body?.ads ?? [] : []
    if (!result.ok) setListNotice(result.message)
    setAds(list)
    // 만든 광고가 하나도 없으면 바로 만들기 칸을 보여 준다
    if (openFormIfEmpty && result.ok && list.length === 0) setView('form')
  }

  function showList() {
    // 만드는 중인 광고는 목록에 안 나오므로 번호를 남겨 두고, 그 밖에는 지운다 (다음에 열 때 목록부터)
    if (isCreating(ad?.status) || ad?.status === 'awaiting') setPendingAdId(adId)
    else saveLastAdId(null)
    setListNotice('')
    openId.current = null
    setAdId(null)
    setAd(null)
    setView('list')
    refreshList()
  }

  // ---- 광고 만들기 ----

  const check = checkAdForm(form, Boolean(photo))
  const photoUrl = photo?.url ?? null

  function setField(key, value) {
    setForm((current) => ({ ...current, [key]: value }))
    setFormError('')
  }

  function changePhoto(file) {
    // 미리보기 주소는 사진을 바꿀 때 버린다
    setPhoto((current) => {
      if (current) URL.revokeObjectURL(current.url)
      return file ? { file, url: URL.createObjectURL(file) } : null
    })
    setFormError('')
  }

  function newAd() {
    setListNotice('')
    setForm(EMPTY_FORM)
    changePhoto(null)
    setFormError('')
    setView('form')
  }

  // 실패하거나 그만둔 뒤 다시 만들기: 넣었던 값은 그대로 둔다
  function backToForm() {
    saveLastAdId(null)
    openId.current = null
    setAdId(null)
    setAd(null)
    setView('form')
  }

  async function startCreate() {
    if (!check.canStart || submitting) return
    setSubmitting(true)
    setFormError('')
    const result = await createAd({ photo: photo.file, form })
    setSubmitting(false)
    if (!result.ok) {
      setFormError(result.message)
      return
    }
    saveLastAdId(result.adId)
    resetEdit()
    openId.current = result.adId
    setAdId(result.adId)
    setAd({ ad_id: result.adId, phase: 'slogan', status: 'queued', stage: null, queue_position: null, message: '', progress: { total: form.designs }, image_url: null, fields: { product_name: form.productName.trim() } })
    setCreateStartedAt(startedAt(`ad:${result.adId}`, { fresh: true }))
    setVersions(null)
    setView('studio')
  }

  async function advance(action, data = {}) {
    if (ad?.status !== 'awaiting' || submitting) return
    setError('')
    setSubmitting(true)
    const result = await advanceAd(adId, { revision: ad.revision, action, ...data })
    setSubmitting(false)
    if (openId.current !== adId) return
    if (!result.ok) {
      if (result.status === 409) await openAd(adId)
      else setError(result.message)
      return
    }
    setCreateStartedAt(startedAt(`ad:${adId}`, { fresh: true }))
    setAd({ ...ad, phase: action === 'revise' ? 'lettering' : action, status: 'queued', stage: null, message: '', progress: { revising: action === 'revise' } })
  }

  // 만드는 중 그만두기. 서버가 아직 정리 중이어도 기다리지 않고 입력 칸으로 돌아간다 (계약 3-2)
  async function cancelCreate() {
    if (!adId || submitting || (!isCreating(ad?.status) && ad?.status !== 'awaiting')) return
    const result = await cancelAd(adId)
    if (!result.ok) {
      if (result.status === 409) await openAd(adId)
      else setError(result.message)
      return
    }
    backToForm()
  }

  // ---- 광고 열기 ----

  async function openAd(id, { resumed = false } = {}) {
    if (id === pendingAdId) setPendingAdId(null)
    resetEdit()
    openId.current = id
    setAdId(id)
    setAd(null)
    setVersions(null)
    setView('studio')
    const result = await getAd(id)
    if (openId.current !== id) return
    if (!result.ok) {
      saveLastAdId(null)
      openId.current = null
      setAdId(null)
      setView('list')
      setListNotice(result.status === 404 && resumed ? SERVER_RESTARTED : result.message)
      refreshList()
      return
    }
    const body = result.body
    saveLastAdId(id)
    setAd(body)
    setCreateStartedAt(startedAt(`ad:${id}`)) // 이 브라우저에서 시작했으면 그 시각, 아니면 다시 연 때부터 잰다
    if (body.status === 'ready') {
      loadVersions(id)
      // 고치는 중에 새로고침했으면 그 고치기를 이어서 묻는다
      if (body.editing_plan_id) setEdit({ planId: body.editing_plan_id, status: 'queued', queue_position: null, startedAt: startedAt(`plan:${body.editing_plan_id}`), fast: null })
    }
  }

  async function refreshAd(id) {
    const result = await getAd(id)
    if (openId.current !== id || !result.ok) return
    setAd(result.body)
    loadVersions(id)
    if (result.body.editing_plan_id) setEdit({ planId: result.body.editing_plan_id, status: 'queued', queue_position: null, startedAt: startedAt(`plan:${result.body.editing_plan_id}`), fast: null })
  }

  async function loadVersions(id) {
    const result = await getAdVersions(id)
    if (openId.current === id && result.ok) setVersions(result.body)
  }

  // ---- 고치기 ----

  function resetEdit() {
    setRequest('')
    setEditPhase('idle')
    setPlan(null)
    setAnswers([])
    setEdit(null)
    setNotice('')
    setError('')
    setNotes([])
    offline.current = 0
  }

  function changeRequest(text) {
    setRequest(text.slice(0, MAX_REQUEST))
    setNotice('')
  }

  // 해석 결과를 받아 다음 단계를 정한다
  function takePlan(body) {
    const read = readPlan(body)
    if (read.empty || !read.planId) {
      setPlan(null)
      setNotice(NOTHING_TO_EDIT)
      setEditPhase('idle')
      return
    }
    setPlan(read)
    setAnswers(read.clarify.map(() => null))
    setEditPhase('planned')
  }

  async function sendRequest() {
    const text = request.trim()
    if (!text || !adId || editPhase !== 'idle' || edit) return
    setNotice('')
    setError('')
    setNotes([])
    setEditPhase('planning')
    const result = await planAdEdit(adId, text)
    if (openId.current !== adId) return
    if (!result.ok) {
      setError(result.message)
      setEditPhase('idle')
      return
    }
    takePlan(result.body)
  }

  function chooseAnswer(index, branch) {
    setAnswers((current) => current.map((value, i) => (i === index ? branch : value)))
  }

  async function sendAnswers() {
    if (!plan || answers.some((value) => !value) || editPhase !== 'planned') return
    setError('')
    setEditPhase('answering')
    const result = await answerAdEdit(adId, plan.planId, answers)
    if (openId.current !== adId) return
    if (!result.ok) {
      setError(result.message)
      if (result.status === 404) {
        setPlan(null)
        setEditPhase('idle')
      } else setEditPhase('planned')
      return
    }
    takePlan(result.body)
  }

  async function applyPlan() {
    if (!plan || plan.clarify.length || editPhase !== 'planned') return
    setError('')
    setEditPhase('starting')
    const result = await applyAdEdit(adId, plan.planId)
    if (openId.current !== adId) return
    if (!result.ok) {
      setError(result.message)
      setPlan(null)
      setEditPhase('idle')
      // 그사이 광고가 바뀌었거나 이미 고치는 중: 최신 상태를 다시 받는다 (고치는 중이면 이어서 묻는다)
      if (result.status === 409 || result.status === 404) refreshAd(adId)
      return
    }
    setEdit({ planId: plan.planId, status: 'queued', queue_position: null, startedAt: startedAt(`plan:${plan.planId}`, { fresh: true }), fast: plan.fast })
    setEditPhase('idle')
  }

  // 해석이 마음에 안 들면 다시 적는다. 서버에 알릴 것은 없다 (계약 3-2). 적은 글은 남긴다
  function rewrite() {
    setPlan(null)
    setAnswers([])
    setEditPhase('idle')
  }

  // ---- 버전 ----

  async function revert(version) {
    if (!adId || edit || editPhase !== 'idle' || version === versions?.current) return
    setError('')
    const result = await revertAdVersion(adId, version)
    if (openId.current !== adId) return
    if (!result.ok) {
      setError(result.message)
      if (result.status === 409) refreshAd(adId)
      return
    }
    const picked = result.body.versions.find((item) => item.id === result.body.current)
    setVersions(result.body)
    setNotes([])
    setPlan(null)
    setAd((current) => ({ ...current, current: result.body.current, image_url: picked?.image_url ?? current.image_url }))
  }

  return {
    view,
    ads,
    listNotice,
    pendingAdId,
    showList,
    newAd,
    openAd,
    form,
    setField,
    photoUrl,
    changePhoto,
    check,
    submitting,
    formError,
    startCreate,
    advance,
    adId,
    ad,
    createStartedAt,
    cancelCreate,
    backToForm,
    versions,
    revert,
    request,
    changeRequest,
    editPhase,
    plan,
    answers,
    chooseAnswer,
    sendAnswers,
    sendRequest,
    applyPlan,
    rewrite,
    edit,
    notice,
    error,
    notes,
  }
}
