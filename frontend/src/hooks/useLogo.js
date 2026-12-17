import { useEffect, useState } from 'react'
import { API_URL, POLL_MS } from '../api/postApi.js'
import { startLogo, savedLogoId, requestLogo, logoPaths } from '../api/logoApi.js'

export function useLogo() {
  const [id, setId] = useState(null)
  const [job, setJob] = useState(null)
  const [action, setAction] = useState('')
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const url = API_URL + '/logos/' + encodeURIComponent(id)
  const waiting = !!id && (!job || ['running', 'queued'].includes(job.status))

  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    const { signal } = controller
    let timer
    async function check() {
      try {
        const result = await requestLogo(url, { signal })
        if (signal.aborted) return
        if (result.logo_id !== id) throw new Error('로고 작업 번호를 확인할 수 없습니다.')
        if (!['running', 'queued', 'ready', 'failed', 'cancelled'].includes(result.status)) {
          throw new Error('로고 작업 상태를 확인할 수 없습니다.')
        }
        if (result.status === 'ready' || (result.status === 'running' && result.candidates?.length)) {
          result.paths = logoPaths(result)
        }
        setJob({ ...result, checkedAt: Date.now() })
        if (['running', 'queued'].includes(result.status)) timer = setTimeout(check, POLL_MS)
        else {
          setAction('')
          setError('')
        }
      } catch (e) {
        if (signal.aborted) return
        setAction('')
        if (e.status === 404) setJob({ status: 'failed', message: e.message })
        else setError(e.message)
      }
    }
    check()
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [id, url, retry])

  async function start(store, regenerate = false) {
    setAction('starting')
    setError('')
    setId(null)
    setJob(null)
    try {
      const next = await startLogo(API_URL, store, regenerate)
      setId(next)
      setRetry(n => n + 1)
    } catch (e) {
      setError(e.message)
    } finally {
      setAction('')
    }
  }

  async function cancel() {
    setError('')
    setAction('cancelling')
    try {
      await requestLogo(url + '/cancel', { method: 'POST' })
    } catch (e) {
      if (e.status !== 409) setError(e.message)
      setAction('')
    }
    setRetry(n => n + 1)
  }

  function resume(store) {
    if (waiting || action) return
    const saved = savedLogoId(API_URL, store)
    if (saved === id) return
    setError('')
    setId(saved)
    setJob(null)
  }

  function refresh() {
    setError('')
    setRetry(n => n + 1)
  }

  return { job, waiting, action, error, start, resume, cancel, refresh }
}
