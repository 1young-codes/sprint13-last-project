import { useContext, useMemo, useState } from 'react'
import { absolute, USE_SAMPLE } from '../api/postApi.js'
import { logoDataUrl } from '../storeLogo.js'
import { StoreContext } from '../hooks/useApp.js'

export default function StoreAvatar({ large = false }) {
  const store = useContext(StoreContext)
  const [broken, setBroken] = useState('')
  const className = large ? 'avatar large' : 'avatar'
  const path = !USE_SAMPLE && store?.logoPath
  const name = store?.name
  const style = store?.logoStyle
  const fallback = useMemo(() => name && logoDataUrl(name, style, 144), [name, style])
  if (path && path !== broken) {
    return <img className={className} src={absolute(path)} alt="" onError={() => setBroken(path)} />
  }
  if (fallback) return <img className={className} src={fallback} alt="" />
  return <span className={className} aria-hidden="true">가게</span>
}
