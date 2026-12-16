import { useEffect, useRef, useState } from 'react'
import {
  cancelPostJob,
  createPostJob,
  getPostJob,
  getUsageSuggestions,
  POLL_MS,
  publishPost,
  redoPhoto,
  reviseCaptions,
  rewriteCaption,
} from '../api/postApi.js'
import { loadStore } from '../api/storeApi.js'
import { publishPosts } from '../api/feedApi.js'
import { EMPTY_FORM, hasStarted, missingFields, parsePrice, toggleUsageSelection, usagePayload, usagePhotoItems } from '../postForm.js'
import { postProgress } from '../postProgress.js'

// 게시글 만들기의 "동작"만 모은 곳. 화면 모양은 들어 있지 않다.
// 컴퓨터 화면(pages/CreatePost.jsx)과 나중에 만들 휴대폰 전용 화면이 이것을 같이 쓴다.
//
// 흐름: ① 입력 → start() → ② 결과 (2초마다 상태를 묻는다) → publish() → ③ 게시 → restart()
//   onPublished(feed): 게시해서 피드가 바뀌었을 때 새 피드 목록을 받는다

// 품목 입력이 멈추고 이만큼 지나면 추천을 묻는다 (글자마다 묻지 않게)
const SUGGEST_DELAY_MS = 700

// 인스타그램 게시글의 첫 장은 늘 대표 사진이다(#37, #51). 그래서 대표 사진은 체크를 꺼서 뺄 수 없다.
export const LOCKED_SLIDES = ['original']

export function useCreatePost({ onPublished } = {}) {
  const [step, setStep] = useState(0) // 0 입력, 1 결과, 2 게시
  const [photo, setPhoto] = useState(null)
  const [photoUrl, setPhotoUrl] = useState('')
  const [form, setForm] = useState(EMPTY_FORM) // 품목, 단위, 가격, 활용 예시, 기타
  const [angles, setAngles] = useState([]) // 고른 카메라 각도 id 목록 (비면 원본 그대로)
  const [job, setJob] = useState(null) // { jobId, angles, status, queue_position, product_photo, usage_example, message }
  const [excluded, setExcluded] = useState([]) // 결과에서 체크를 꺼서 뺀 사진 key 목록
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState('') // 서버가 돌려준 한국어 문장
  const [publishing, setPublishing] = useState(false)
  const [publishError, setPublishError] = useState('') // 인스타그램에 올리지 못했을 때 서버가 준 한국어 문장
  const [published, setPublished] = useState(null) // { product, usage } 각 게시글을 인스타그램에 올린 결과
  const [redoing, setRedoing] = useState(null) // 다시 만드는 중인 것 { kind: 'photo' | 'caption' | 'revise', post, angle }
  const [redoError, setRedoError] = useState('') // 다시 만들기를 서버가 거절했을 때의 한국어 문장
  const redoSending = useRef(false) // 다시 만들기 요청의 답을 기다리는 중인지
  const [found, setFound] = useState({ name: '', list: [] }) // 어떤 품목으로 받은 활용 예시 후보인지

  // 사진이 바뀌면 미리보기 주소를 새로 만들고, 이전 주소는 정리한다.
  function changePhoto(file) {
    if (photoUrl) URL.revokeObjectURL(photoUrl)
    setPhoto(file)
    setPhotoUrl(file ? URL.createObjectURL(file) : '')
  }

  // 생성 중이면 일정 간격으로 상태를 묻는다.
  useEffect(() => {
    if (!job || (job.status !== 'queued' && job.status !== 'running')) return undefined
    const timer = setTimeout(async () => {
      const next = await getPostJob(job.jobId)
      // 답을 기다리는 동안 "이전"이나 "다시 시작"으로 작업이 바뀌었으면 덮지 않는다 (그만둔 작업이 되살아나지 않게)
      setJob((current) => (current?.jobId !== job.jobId ? current : { jobId: job.jobId, angles: job.angles, usageCount: job.usageCount, startedAt: job.startedAt, ...next }))
    }, POLL_MS)
    return () => clearTimeout(timer)
  }, [job])

  // 품목을 다 쓰고 잠깐 멈추면 활용 예시 후보를 묻는다. 품목을 또 바꾸면 이전 요청은 취소한다.
  // 후보는 받은 품목 이름과 같이 저장해서, 품목이 바뀌면 이전 후보가 보이지 않는다.
  const productName = form.productName.trim()
  const suggestions = found.name === productName ? found.list : []
  const suggesting = productName !== '' && found.name !== productName
  // 같은 품목으로 이미 받은 후보가 있으면 다시 묻지 않는다 (AD-87).
  // 추천 서버는 물을 때마다 이름을 조금씩 다르게 준다("도미회" → "자연산 도미 회").
  // "게시글 더 만들기" 뒤 같은 품목을 넣으면 예전 후보가 바로 보이는데, 다시 물으면 15초 뒤 목록이 통째로 바뀌어
  // 눌러 둔 체크가 풀리고, 다시 누르면 비슷한 항목이 활용 예시 칸에 두 번 들어갔다 (12/4 시연4 3:58~).
  // 다만 빈 목록(추천 실패 포함)은 기억하지 않는다. 품목을 지우거나 바꾸면 버려서, 같은 품목을 다시 쓰면 다시 묻는다.
  // 같은 품목 그대로 두면 다시 묻지 않으므로 계속 되풀이해 묻지는 않는다 (상훈님 #66 의견).
  if (found.name && found.name !== productName && found.list.length === 0) setFound({ name: '', list: [] })
  const foundName = found.name
  useEffect(() => {
    if (!productName || foundName === productName) return undefined
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      const list = await getUsageSuggestions(productName, { signal: controller.signal })
      if (!controller.signal.aborted) setFound({ name: productName, list })
    }, SUGGEST_DELAY_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [productName, foundName])

  function pickSuggestion(suggestion) {
    setForm((prev) => ({ ...prev, usageSelections: toggleUsageSelection(prev.usageSelections, suggestion) }))
  }

  function setField(name, value) {
    setForm((prev) => ({ ...prev, [name]: value }))
  }

  const price = parsePrice(form.price)
  const priceError = form.price.trim() !== '' && price === null
  const missing = missingFields(photo, form)
  const canStart = missing.length === 0
  const started = hasStarted(photo, form) // 무엇이든 넣은 뒤부터 빠진 칸 안내를 빨갛게 보인다
  const usageCount = usagePhotoItems(form).length

  async function start() {
    setSubmitting(true)
    setSubmitError('')
    try {
      const { jobId } = await createPostJob({
        photo,
        productName: form.productName.trim(),
        unit: form.unit.trim(),
        priceKrw: price,
        ...usagePayload(form),
        notes: form.notes.trim(),
        tone: form.tone.trim() || loadStore().mood,
        angles,
      })
      // startedAt: 지난 시간을 보여 주려고, usageCount: 활용 예시 사진 수만큼 예상 시간을 늘리려고
      setJob({ jobId, status: 'queued', angles, usageCount, startedAt: Date.now() })
      setExcluded([])
      setRedoing(null) // 새 게시글을 만들 때 이전 다시 만들기 안내가 남지 않게 (원영님 #53 리뷰)
      setRedoError('')
      setStep(1)
    } catch (error) {
      setSubmitError(error.message)
    } finally {
      setSubmitting(false)
    }
  }

  function toggleSlide(key) {
    if (LOCKED_SLIDES.includes(key)) return
    setExcluded((prev) => (prev.includes(key) ? prev.filter((x) => x !== key) : [...prev, key]))
  }

  // 인스타그램에 제품 소개, 활용 예시 순서로 올리고, 내 피드에 저장한 뒤 ③ 게시로 넘어간다.
  // 제품 소개는 대표 사진 뒤에 체크가 켜진 각도 사진을 붙여 여러 장으로 올린다.
  // 제품 소개를 못 올리면 결과 화면에 남아서 다시 누를 수 있게 한다.
  // 활용 예시는 사진이 없으면(서버 409) 인스타그램에는 건너뛰고 내 피드에만 저장한다.
  async function publish() {
    setPublishing(true)
    setPublishError('')
    try {
      const { chosen, publishAngles } = postProgress(job, excluded)
      const product = await publishPost(job.jobId, 'product_photo', publishAngles)
      if (!product.ok) {
        setPublishError(product.message)
        return
      }
      const usageReady = Boolean(job.usage_example?.image_url && job.usage_example?.caption)
      let usage = usageReady ? await publishPost(job.jobId, 'usage_example') : { ok: false, status: 409 }
      if (!usage.ok && usage.status === 409 && !usageReady) {
        usage = { ...usage, skipped: true, message: '활용 예시 사진이 아직 없어서 인스타그램에는 올리지 않았습니다.' }
      }

      const feed = await publishPosts({
        productName: form.productName.trim(),
        productImages: chosen.map((slide) => slide.url),
        product: job.product_photo,
        usage: job.usage_example,
        permalinks: { product: product.permalink, usage: usage.ok ? usage.permalink : null },
      })
      onPublished?.(feed)
      setPublished({ product, usage })
      // 올리는 동안 다른 단계로 갔다면 그 화면을 덮지 않는다 (게시글은 피드에 저장된다)
      setStep((current) => (current === 1 ? 2 : current))
    } finally {
      setPublishing(false)
    }
  }

  // 다시 만들기: 서버에 부탁하고, 받아 주면 작업을 다시 running으로 두어 2초마다 묻기를 다시 시작한다.
  // 서버는 다시 만드는 부분만 비우고, 끝나면 ready로 돌아간다.
  // 버튼을 빠르게 두 번 누르면 두 번째 요청이 409로 거절되어 빨간 안내가 남는다. 답을 기다리는 동안은 다시 보내지 않는다.
  async function requestRedo(call, info) {
    if (redoSending.current) return
    redoSending.current = true
    setRedoError('')
    try {
      const result = await call()
      if (!result.ok) {
        setRedoError(result.message)
        return
      }
      setRedoing(info)
      setJob((prev) => ({ ...prev, status: 'running', startedAt: Date.now() }))
    } finally {
      redoSending.current = false
    }
  }

  // slideKey: 제품 소개는 각도 id, 활용 예시는 활용 예시 이름(예전 서버는 'usage'). 대표 사진('original')은 다시 만들 수 없다(#48)
  // 활용 예시도 다시 만들 사진 이름을 angle에 담는다. 결과 화면이 그 사진에만 "다시 만드는 중"을 띄운다
  function redoPhotoOf(slideKey, post = 'product_photo') {
    if (post === 'product_photo' && slideKey === 'original') return Promise.resolve()
    const info = post === 'usage_example'
      ? { kind: 'photo', post, angle: slideKey === 'usage' ? null : slideKey }
      : { kind: 'photo', post, angle: slideKey }
    return requestRedo(() => redoPhoto(job.jobId, info), info)
  }

  function rewriteCaptionOf(post, request) {
    const info = { kind: 'caption', post, request }
    return requestRedo(() => rewriteCaption(job.jobId, info), info)
  }

  function reviseBoth(request) {
    const info = { kind: 'revise', request }
    return requestRedo(() => reviseCaptions(job.jobId, request), info)
  }

  // 결과에서 "이전": 만드는 중(다시 만드는 중 포함)이면 서버에 그만두라고 알리고 입력 화면으로 간다 (AD-95).
  // 12/4 시연에서 이전 뒤 다시 시작하면 앞 작업을 끝까지 만드느라 새 작업이 약 5분 기다렸다.
  // 입력 화면에서는 "다음"으로 새 작업을 만들기 때문에, 그만둔 작업은 화면에서도 지운다.
  function backToInput() {
    if (job && (job.status === 'queued' || job.status === 'running')) {
      cancelPostJob(job.jobId)
      setJob(null)
      setRedoing(null)
    }
    setStep(0)
  }

  function restart() {
    changePhoto(null)
    setForm(EMPTY_FORM)
    setAngles([])
    setJob(null)
    setExcluded([])
    setPublishError('')
    setPublished(null)
    setRedoing(null)
    setRedoError('')
    setStep(0)
  }

  return {
    step,
    // ① 입력
    photo,
    photoUrl,
    changePhoto,
    form,
    setField,
    suggestions,
    suggesting,
    pickSuggestion,
    angles,
    setAngles,
    priceError,
    usageCount,
    missing,
    canStart,
    started,
    submitting,
    submitError,
    start,
    // ② 결과
    job,
    excluded,
    toggleSlide,
    backToInput,
    publishing,
    publishError,
    publish,
    lockedSlides: LOCKED_SLIDES,
    published,
    // 다시 만들기 (작업이 다시 ready가 되면 redoing은 null로 보인다)
    redoing: job && (job.status === 'queued' || job.status === 'running') ? redoing : null,
    redoError,
    redoPhoto: redoPhotoOf,
    rewriteCaption: rewriteCaptionOf,
    reviseCaptions: reviseBoth,
    // ③ 게시
    restart,
  }
}
