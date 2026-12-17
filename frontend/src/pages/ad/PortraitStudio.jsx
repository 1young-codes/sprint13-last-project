import { useEffect, useMemo, useRef, useState } from 'react'
import { formatElapsed } from '../../postForm.js'
import { API_URL } from '../../api/postApi.js'
import { advanceAd, getAd, proofUrl, cancelAd } from '../../api/adApi.js'
import { loadStore } from '../../api/storeApi.js'
import { H, W, initial, loadImage, render, renderScene, canvas, phoneOverlay, detectPhone, validPhone, phoneDefault } from './portraitCanvas.js'
import { portrait, finishPoster } from './portraitFace.js'
import AdApproval from './AdApproval.jsx'
import './PortraitStudio.css'

const names = {person:'인물', title:'제목', logo:'로고'}
const tabs = ['인물', '배경', '글자', '로고', '완성', '게시']
const promo = '해외 강연과 강의 영상에 한국어 자막을 붙이는 Windows 및 Android 앱. 기기에서 음성을 받아쓰고 글만 Gemini에 전달합니다.'
const scene = '네이비와 코발트블루 조명, 뒤쪽에 흐릿한 스튜디오 창문, 앱 출시 광고 사진용 배경'
const form = fields => {
  const body = new FormData()
  for (const [k,v] of Object.entries(fields)) body.append(k,v)
  return {method:'POST', body}
}
async function api(path, opts) {
  if (!API_URL) throw Error('이미지 생성과 게시에는 실제 서버 연결이 필요해요.')
  const res=await fetch(API_URL+path,opts)
  const data=await res.json()
  if(!res.ok) throw Error(data.detail || '서버 요청에 실패했어요.')
  return data
}

const imageStages = {
  portrait_reference:'인물 설명을 영어로 정리 중',
  portrait_scene:'배경 설명을 영어로 정리 중',
  portrait_encode:'그림에 쓸 문구 변환 중',
  portrait_load:'이미지 모델 준비 중',
  portrait_draw:'이미지 생성 중',
  portrait_save:'사진 저장 중',
  portrait_finish:'결과 불러오는 중',
}

function ImageProgress({ad, busy}) {
  const label=busy==='초안 불러오는 중' ? (ad.phase==='reference'?'참조 사진 생성 중':'배경 만드는 중') : busy
  const [seconds,setSeconds]=useState(()=>ad?.status==='running'?ad.progress?.elapsed||0:0)
  useEffect(()=>{
    const timer=setInterval(()=>setSeconds(s=>s+1),1000)
    return ()=>clearInterval(timer)
  },[])
  const p=ad?.progress ?? {}
  const queued=ad?.status==='queued'
  const running=ad?.status==='running'
  const preparing=ad?.phase==='slogan'
  const elapsed=running ? Math.max(seconds,p.elapsed||0) : seconds
  const stage=queued ? '대기 중 · 앞에 '+(ad.queue_position??0)+'건'
    : preparing && running ? '앱 설명과 슬로건 준비 중'
    : running ? imageStages[p.step] || '생성 준비 중' : '요청 전송 중'
  const percent=running && !preparing ? p.percent : undefined
  return <div className="portrait-progress" role="status">
    <strong>{label}</strong><span>{formatElapsed(elapsed*1000)} 경과</span>
    <progress aria-label={label} max="100" value={percent}/>
    <span>{stage}{running && p.iterations ? ' · '+p.iteration+' / '+p.iterations+'단계' : ''}</span>
    <b>{percent!=null ? percent+'%' : ''}</b>
  </div>
}

function Photo({label, onImage, onError, disabled}) {
  return <label>{label}<input type="file" disabled={disabled} accept="image/jpeg,image/png,image/webp" onChange={async e=>{
    const file=e.target.files[0]
    if(!file) return
    try {
      if(file.size>15*1024*1024) throw Error('15MB 이하 파일을 선택해 주세요.')
      onImage(await loadImage(file))
    } catch {onError('15MB 이하의 사진 파일을 확인해 주세요.')}
  }} /></label>
}

function Phone({person,points,setPoints}) {
  const ref=useRef()
  useEffect(()=>{
    const ctx=ref.current.getContext('2d')
    ctx.clearRect(0,0,person.width,person.height)
    ctx.drawImage(person,0,0)
    ctx.strokeStyle='#12edaf';ctx.lineWidth=3;ctx.beginPath()
    points.forEach(({x,y})=>ctx.lineTo(x,y))
    if(points.length===4) ctx.closePath()
    ctx.stroke()
    ctx.fillStyle='#12edaf'
    points.forEach(({x,y})=>{ctx.beginPath();ctx.arc(x,y,person.width/80,0,7);ctx.fill()})
  },[person,points])
  return <div>
    <p>{validPhone(points)?'표시된 네 모서리가 화면에 맞는지 확인하세요.':points.length===4?'모서리 순서를 확인하고 다시 지정하세요.':'휴대폰 화면의 왼쪽 위부터 시계 방향으로 네 모서리를 눌러 주세요.'} ({points.length}/4)</p>
    <canvas ref={ref} width={person.width} height={person.height} onClick={e=>{
      const r=e.currentTarget.getBoundingClientRect()
      if(points.length<4) setPoints([...points,{x:(e.clientX-r.left)*person.width/r.width,y:(e.clientY-r.top)*person.height/r.height}])
    }}/>
    <button className="link" onClick={()=>setPoints([])}>모서리 다시 지정</button>
  </div>
}

function Publish({canvasRef,caption,setCaption,enabled}) {
  const [key,setKey]=useState('')
  const [account,setAccount]=useState(null)
  const [result,setResult]=useState(null)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  async function send(confirmPost) {
    if(confirmPost && !window.confirm('@'+account.username+'에 현재 포스터와 글을 실제로 게시할까요?')) return
    setBusy(true)
    setError('')
    try {
      const headers={'X-Publish-Key':key}
      if(!confirmPost) setAccount(await api('/portrait/account',{headers}))
      else {
        const photo=await new Promise(resolve=>canvasRef.current.toBlob(resolve,'image/jpeg',.96))
        if(!photo) throw Error('포스터를 저장하지 못했어요.')
        setResult(await api('/portrait/publish',{...form({photo,caption,username:account.username}),headers}))
      }
    } catch(e){setError(e.message)}
    finally {setBusy(false)}
  }
  return <>
    <label>게시글<textarea rows={6} maxLength={2200} value={caption} onChange={e=>setCaption(e.target.value)}/></label>
    <button className="secondary" onClick={()=>{
      const a=document.createElement('a')
      a.download='인물광고.png'
      a.href=canvasRef.current.toDataURL()
      a.click()
    }}>포스터 저장 · 1080 × 1350</button>
    <p>실제 계정을 확인한 뒤 게시를 확정하면 완성 이미지가 서버와 임시 저장소를 거쳐 Instagram에 전달됩니다.</p>
    <label>서버 게시 키<input type="password" autoComplete="off" placeholder="인스타그램 비밀번호가 아닙니다" value={key}
      disabled={busy} onChange={e=>{setAccount(null);setKey(e.target.value)}}/></label>
    {!account ? <button className="secondary" disabled={busy} onClick={()=>send(false)}>게시 계정 확인</button>
      : <button className="primary" disabled={!enabled||busy||!!result||!caption.trim()} onClick={()=>send(true)}>@{account.username}에 실제 게시</button>}
    {result && <p>게시 완료 {result.permalink && <a href={result.permalink} target="_blank" rel="noreferrer">게시물 열기</a>}</p>}
    {error && <p role="alert">{error}</p>}
  </>
}

export default function PortraitStudio({close}) {
  const [step,setStep]=useState(0)
  const [name,setName]=useState('영상 번역 오버레이')
  const [features,setFeatures]=useState(promo)
  const [cta,setCta]=useState('Windows · Android')
  const [selfie,setSelfie]=useState(null),[reference,setReference]=useState(null)
  const [pose,setPose]=useState('네이비 정장에 흰 셔츠를 입은 30대 한국인 남성. 카메라를 보고 미소 지으며 가슴 옆에 스마트폰을 세로로 들어 빈 화면을 정면으로 보여주는 상반신 사진.')
  const [generated,setGenerated]=useState(null)
  const [refVersion,setRefVersion]=useState(0)
  const [edit,setEdit]=useState(null)
  const [cutout,setCutout]=useState(true)
  const [person,setPerson]=useState(null),[screen,setScreen]=useState(null)
  const [points,setPoints]=useState([])
  const [phone,setPhone]=useState(phoneDefault)
  const [placement,setPlacement]=useState('auto')
  const [light,setLight]=useState(true)
  const savedLogo=useMemo(()=>step===3?loadStore().logoPath:null,[step])
  const [final,setFinal]=useState(null)
  const [layers,setLayers]=useState(initial),[active,setActive]=useState('person')
  const [shadow,setShadow]=useState(28)
  const [color,setColor]=useState('#2753a0'),[bg,setBg]=useState(null),[prompt,setPrompt]=useState(scene)
  const [headline,setHeadline]=useState('외국어 강의도\n한국어 자막으로')
  const [title,setTitle]=useState(null),[logo,setLogo]=useState(null),[logos,setLogos]=useState([])
  const [caption,setCaption]=useState(promo)
  const [ad,setAd]=useState(null),[busy,setBusy]=useState(''),[error,setError]=useState('')
  const [approval,setApproval]=useState(false)
  const canvasRef=useRef(),drag=useRef(),running=useRef(false)
  const inPhone=placement==='phone'||(placement==='auto'&&validPhone(points))
  const editingPhone=inPhone&&active==='logo'
  const layer=editingPhone?phone:layers[active]
  const update=values=>editingPhone?setPhone(old=>({...old,...values})):setLayers(old=>({...old,[active]:{...old[active],...values}}))
  const display=useMemo(()=>phoneOverlay(person,screen,points,inPhone?logo:null,phone,light),
    [person,screen,points,inPhone,logo,phone,light])
  const design=useMemo(()=>({layers,person,display,logo:inPhone?null:logo,title,bg,name,cta,headline,color,shadow}),
    [layers,person,display,inPhone,logo,title,bg,name,cta,headline,color,shadow])
  const complete=final?.design===design
  const missingPhone=(screen||(inPhone&&logo))&&!validPhone(points)
  const finishing=busy==='최종 포스터 만드는 중'
  const editing=step<4
  useEffect(()=>{
    render(canvasRef.current,design,!editing&&complete?final.image:null)
  },[design,complete,final,editing])

  function finish(ai){
    run(ai?'최종 포스터 만드는 중':'포스터 조판 중',async()=>{
      setEdit(null)
      const scene=canvas(W,H)
      renderScene(scene,design)
      const image=ai?await finishPoster(scene,setEdit):scene
      setFinal({design,image,ai})
    })
  }

  useEffect(()=>{
    const id=new URLSearchParams(window.location.search).get('draft')
    if(!id || !/^\d{8}-\d{6}-[a-f0-9]{6}$/.test(id)) return
    run('초안 불러오는 중',async()=>{
      const r=await getAd(id)
      if(!r.ok || !r.body.portrait) throw Error('인물 포스터 초안을 찾지 못했어요.')
      const a=await poll(id)
      setName(a.fields.product_name)
      setFeatures(a.fields.usage_example)
      if(a.caption) setCaption(a.caption)
      if(a.headline) setHeadline(a.headline)
      if(a.reference) setGenerated(API_URL+'/ads/'+id+'/reference/'+a.reference)
      if(a.background) setBg(await loadImage(API_URL+'/ads/'+id+'/background/'+a.background))
    })
  },[])

  async function run(message,fn) {
    if(running.current) return
    running.current=true
    setBusy(message);setError('')
    try{await fn()} catch(e){setError(e.message)}
    finally {running.current=false;setBusy('')}
  }
  async function poll(id) {
    for(;;){
      const r=await getAd(id)
      if(!r.ok) throw Error(r.message)
      const a=r.body
      setAd(a)
      if(a.status==='awaiting') {
        if(a.message) setError(a.message)
        return a
      }
      if(!['queued','running'].includes(a.status)) throw Error(a.message||'생성이 중단됐어요.')
      await new Promise(resolve=>setTimeout(resolve,2200))
    }
  }
  async function start() {
    if(ad && ad.status==='awaiting') return ad
    if(ad && ['queued','running'].includes(ad.status)) return poll(ad.ad_id)
    const {ad_id}=await api('/ads/portrait',form({product_name:name,usage_example:features,idea:prompt}))
    const a=await poll(ad_id)
    if(a.caption) setCaption(old=>old===promo?a.caption:old)
    return a
  }
  async function advance(action,data={}) {
    if(action==='poster'){
      return run('글자 불러오는 중',async()=>{
        setTitle(await loadImage(proofUrl(ad.ad_id,data.selected)))
        setHeadline(ad.headline);setActive('title');setApproval(false)
      })
    }
    return run('글자 만드는 중',async()=>{
      const r=await advanceAd(ad.ad_id,{action,revision:ad.revision,...data})
      if(!r.ok) throw Error(r.message)
      await poll(ad.ad_id)
    })
  }
  function makeReference(){
    run('참조 사진 생성 중',async()=>{
      const a=await start()
      const r=await advanceAd(a.ad_id,{revision:a.revision,action:'reference',style:pose})
      if(!r.ok) throw Error(r.message)
      const next=await poll(a.ad_id)
      if(next.reference===next.revision) setGenerated(API_URL+'/ads/'+a.ad_id+'/reference/'+next.reference)
    })
  }
  function background(){
    run('배경 만드는 중',async()=>{
      const a=await start()
      const style=prompt.slice(0,135)+' / 인물 중심 '+Math.round(layers.person.x/W*100)+'%, '+Math.round(layers.person.y/H*100)+'%, 제목 중심 '+Math.round(layers.title.x/W*100)+'%, '+Math.round(layers.title.y/H*100)+'%'
      const r=await advanceAd(a.ad_id,{revision:a.revision,action:'background',style})
      if(!r.ok) throw Error(r.message)
      const next=await poll(a.ad_id)
      if(next.background===next.revision) setBg(await loadImage(API_URL+'/ads/'+a.ad_id+'/background/'+next.background))
    })
  }
  function makeLogos(){
    run('로고 후보 만드는 중',async()=>{
      const {logo_id}=await api('/logos',form({store_name:name,category:'앱 서비스',note:features.slice(0,150),logo_type:'symbol_only'}))
      for(;;){
        const result=await api('/logos/'+logo_id)
        if(result.status==='ready'){setLogos(result.candidates);return}
        if(!['queued','running','creating'].includes(result.status)) throw Error(result.message||'생성에 실패했어요.')
        await new Promise(resolve=>setTimeout(resolve,3000))
      }
    })
  }
  function move(e){
    const d=drag.current
    if(!d) return
    const dx=(e.clientX-d.x)*W/e.currentTarget.clientWidth, dy=(e.clientY-d.y)*H/e.currentTarget.clientHeight
    const clamp=(v,max)=>Math.min(max,Math.max(-max,v))
    if(editingPhone) update({x:Math.max(0,Math.min(100,d.layer.x+dx/4)),y:Math.max(0,Math.min(100,d.layer.y+dy/6))})
    else if(d.turn) update({yaw:clamp(d.layer.yaw+dx/5,42),pitch:clamp(d.layer.pitch-dy/5,38)})
    else update({x:Math.max(0,Math.min(W,d.layer.x+dx)),y:Math.max(0,Math.min(H,d.layer.y+dy))})
  }
  function tab(i){
    if(i===5&&!complete) i=4
    if(i===3&&placement==='auto'&&validPhone(points)) setPlacement('phone')
    setStep(i);setApproval(false);setError('')
    if(i===0||i===2||i===3) setActive(['person','','title','logo'][i])
  }
  function resetPhoto(fn,image){
    fn(image);setPerson(null);setPoints([])
  }
  const makingImage=busy==='참조 사진 생성 중'||busy==='배경 만드는 중'||
    (busy==='초안 불러오는 중' && ['reference','background'].includes(ad?.phase))
  const disabled=!!busy||!name.trim()||!features.trim()
  return <section className="page portraits">
    <div className="ad-head">
      <button className="link" onClick={()=>{if(!person||window.confirm('편집 화면을 닫으면 기기의 사진 배치가 사라집니다. 닫을까요?'))close()}}>← 광고 만들기</button>
      <h2>인물 포스터</h2>
    </div>
    <div className="portrait-work">
      <div className="portrait-preview">
        <canvas ref={canvasRef} width={W} height={H} aria-label="인물 광고 미리보기"
          onPointerDown={e=>{if(!editing)return;e.currentTarget.setPointerCapture(e.pointerId);drag.current={x:e.clientX,y:e.clientY,layer,turn:active==='person'&&e.shiftKey}}}
          onPointerMove={move} onLostPointerCapture={()=>{drag.current=null}}
          onWheel={e=>editing&&update({w:editingPhone?Math.max(10,Math.min(100,layer.w-e.deltaY*.1)):Math.max(60,Math.min(1950,layer.w-e.deltaY*.7))})}/>
        {editing && <>
        <div className="portrait-buttons">{Object.entries(names).map(([key,text])=>
          <button key={key} aria-pressed={active===key} onClick={()=>setActive(key)}>{text}</button>)}
          <button onClick={()=>update(editingPhone?phoneDefault:initial[active])}>위치 초기화</button></div>
        <p>선택한 요소를 드래그해 이동하세요. 휠로 확대하고 Shift를 누른 채 인물을 끌면 기울어집니다.</p>
        {[editingPhone?['w','화면 내 너비',10,100]:['w','너비',60,1950],['rotation','회전',-180,180],...(active==='person'?
          [['yaw','좌우 기울기',-42,42],['pitch','상하 기울기',-38,38]]:[])].map(([k,t,min,max])=>
          <label className="portrait-range" key={k}>{t}<input type="range" min={min} max={max} value={layer[k]}
            onChange={e=>update({[k]:Number(e.target.value)})}/><span>{Math.round(layer[k])}{k==='w'?(editingPhone?'%':'px'):'°'}</span></label>)}
        </>}
      </div>
      <div>
        <div className="portrait-buttons">{tabs.map((t,i)=><button key={t} disabled={finishing} aria-pressed={i===step} onClick={()=>tab(i)}>{t}</button>)}</div>
        <div className="card portrait-form">
          {makingImage && <ImageProgress ad={ad} busy={busy}/>}
          {(finishing||busy==='머리 전체 합성 중') && <div className="portrait-progress" role="status">
            <strong>{busy}</strong><span>{edit?.total ? edit.step+' / '+edit.total+'단계' : ''}</span>
            <progress aria-label={busy} max={edit?.total||1} value={edit?.step}/>
            <span>{!edit?'사진 확인 중':edit.ahead!=null?'앞에 대기 중인 작업 '+edit.ahead+'건':edit.step===edit.total?'사진 정리 중':'Qwen으로 합성 중'}</span>
          </div>}
          {busy && !finishing && busy!=='머리 전체 합성 중' && !makingImage && <p role="status">{busy}… {ad?.status==='queued'?'대기 중':ad?.status==='running'&&ad.progress?.candidate>0?ad.progress.candidate+' / '+ad.progress.total:''}</p>}
          {error && <p role="alert">{error}</p>}
          {step===0 && <>
            <h3>어떤 앱을 홍보할까요?</h3>
            <label>앱 이름<input value={name} maxLength={30} disabled={!!busy} onChange={e=>{setName(e.target.value);setAd(null)}}/></label>
            <label>앱 설명<textarea rows={3} maxLength={200} disabled={!!busy} value={features} onChange={e=>{setFeatures(e.target.value);setAd(null)}}/></label>
            <h3>사진을 합성해 보세요</h3>
            <p>참조 사진을 생성하거나 직접 올려 주세요. 헤어스타일까지 바꾸려면 정수리와 귀가 잘 보이는 정면 셀카도 추가하세요.</p>
            <Photo disabled={!!busy} label="내 셀카 (선택)" onImage={im=>resetPhoto(setSelfie,im)} onError={setError}/>
            <label>참조 사진으로 만들 인물과 자세<textarea rows={4} maxLength={200} value={pose} onChange={e=>setPose(e.target.value)}/></label>
            <button className="secondary" disabled={disabled||!pose.trim()} onClick={makeReference}>
              {generated?'참조 사진 다시 생성':'참조 사진 생성'}
            </button>
            {generated && <>
              {ad?.status==='awaiting' && ad.phase==='reference' && !ad.message &&
                <p>참조 사진 생성 완료 · 100%</p>}
              <img className="portrait-reference" src={generated} alt="생성한 참조 사진"/>
              <button className="secondary" disabled={!!busy||reference?.source===generated} onClick={()=>run('참조 사진 적용 중',async()=>{
                const image=await loadImage(generated)
                image.source=generated
                setRefVersion(v=>v+1)
                resetPhoto(setReference,image)
              })}>{reference?.source===generated?'참조 사진으로 선택됨':'이 사진을 참조로 선택'}</button>
            </>}
            <Photo disabled={!!busy} key={refVersion} label="또는 참조 사진 직접 올리기" onImage={im=>resetPhoto(setReference,im)} onError={setError}/>
            {reference && <button disabled={!!busy} className="link" onClick={()=>{resetPhoto(setReference,null);setRefVersion(v=>v+1)}}>참조 사진 빼기</button>}
            <label><input type="checkbox" checked={cutout} onChange={e=>setCutout(e.target.checked)}/> 인물 배경 제거</label>
            {selfie && reference && <p>합성을 누르면 셀카의 머리 부분과 참조 사진을 프로젝트 서버로 보냅니다. Qwen이 얼굴과 머리카락을 함께 다시 그립니다. GPT에는 사진을 보내지 않습니다.</p>}
            <button className="primary" disabled={(!selfie&&!reference)||!!busy} onClick={()=>run(selfie&&reference?'머리 전체 합성 중':'기기에서 인물 처리 중',async()=>{
              setEdit(null)
              const result=await portrait(selfie||reference,selfie?reference:null,cutout,setEdit)
              setPerson(result)
              setPoints(detectPhone(result.getContext('2d').getImageData(0,0,result.width,result.height)))
              setActive('person')
            })}>{selfie&&reference?'서버에서 머리 전체 합성':'인물 배치'}</button>
            {person && <>
              <Photo label="휴대폰에 표시할 앱 캡처" onImage={setScreen} onError={setError}/>
              {screen && <button className="link" onClick={()=>setScreen(null)}>앱 캡처 빼기</button>}
              {screen && <Phone person={person} points={points} setPoints={setPoints}/>}
            </>}
          </>}
          {step===1 && <>
            <h3>인물 뒤에 어떤 공간을 둘까요?</h3>
            <label>배경 설명<textarea rows={4} maxLength={135} value={prompt} onChange={e=>setPrompt(e.target.value)}/></label>
            <button className="primary" disabled={disabled||!prompt.trim()} onClick={background}>배경 생성</button>
            <Photo label="직접 배경 사진 사용" onImage={setBg} onError={setError}/>
            <label>기본 배경색 <input type="color" value={color} onChange={e=>{setBg(null);setColor(e.target.value)}}/></label>
            <label>인물 그림자 <input type="range" min="0" max="80" value={shadow} onChange={e=>setShadow(+e.target.value)}/></label>
          </>}
          {step===2 && <>
            <h3>제목과 다운로드 안내</h3>
            <label>직접 입력 · 줄바꿈 가능<textarea rows={2} value={headline} maxLength={48} onChange={e=>{setHeadline(e.target.value);setTitle(null)}}/></label>
            <label>하단 안내<input value={cta} maxLength={40} onChange={e=>setCta(e.target.value)}/></label>
            {!approval && <button className="primary" disabled={disabled} onClick={()=>run('슬로건 기획 중',async()=>{
              await start();setApproval(true)
            })}>{ad?'슬로건과 시안 보기':'슬로건 추천받기'}</button>}
            {approval && ad && <AdApproval key={ad.revision+ad.status} elapsed={null} studio={{
              ad, advance, submitting:!!busy,showList:()=>setApproval(false),cancelCreate:async()=>{
                const r=await cancelAd(ad.ad_id)
                if(r.ok){setAd(null);setApproval(false)}
              },
            }}/>}
          </>}
          {step===3 && <>
            <h3>브랜드 로고</h3>
            {savedLogo && <button className="secondary" onClick={()=>run('로고 적용 중',async()=>{
              setLogo(await loadImage(API_URL+savedLogo))
            })}>가게 설정에서 고른 로고 사용</button>}
            {person && <>
              <div className="portrait-buttons">
                <button aria-pressed={inPhone} onClick={()=>setPlacement('phone')}>휴대폰에 합성</button>
                <button aria-pressed={!inPhone} onClick={()=>setPlacement('poster')}>포스터에 배치</button>
              </div>
              {inPhone && <>
                <p>로고가 화면의 각도와 인물의 움직임을 따라갑니다. 미리보기에서 끌어 위치를 조절하세요.</p>
                {!screen && <label><input type="checkbox" checked={light} onChange={e=>setLight(e.target.checked)}/> 밝은 휴대폰 화면</label>}
                <details open={!validPhone(points)}><summary>휴대폰 화면 위치 확인 및 수정</summary>
                  <Phone person={person} points={points} setPoints={setPoints}/>
                </details>
              </>}
            </>}
            <Photo label="내 로고 또는 앱 아이콘" onImage={setLogo} onError={setError}/>
            <button className="secondary" disabled={disabled} onClick={makeLogos}>앱 설명으로 로고 4개 만들기</button>
            <div className="portrait-logos">{logos.map(item=><button key={item.image_url} onClick={()=>run('로고 적용 중',async()=>{
              setLogo(await loadImage(API_URL+item.image_url));setActive('logo')
            })}><img src={API_URL+item.image_url} alt={item.model+' 로고'}/></button>)}</div>
            {logo && <button className="link" onClick={()=>setLogo(null)}>로고 빼기</button>}
          </>}
          {step===4 && <>
            <h3>최종 포스터 만들기</h3>
            <p>현재 구도와 글자, 로고를 유지합니다. AI 조명을 선택하면 인물과 배경이 합쳐진 사진을 프로젝트 서버로 보내 빛과 그림자를 맞춥니다.</p>
            {missingPhone && <button className="secondary" onClick={()=>tab(inPhone?3:0)}>휴대폰 모서리 지정하기</button>}
            {!person && <p>인물 탭에서 사진을 먼저 배치해 주세요.</p>}
            <button className="primary" disabled={!person||!!missingPhone||!!busy} onClick={()=>finish(true)}>AI 조명으로 포스터 만들기</button>
            <button className="secondary" disabled={!person||!!missingPhone||!!busy} onClick={()=>finish(false)}>현재 배치 그대로 완성</button>
            {complete && !busy && <>
              <p role="status">{final.ai?'AI 조명을 적용한':'현재 배치로 만든'} 포스터가 완성됐어요.</p>
              <button className="primary" onClick={()=>tab(5)}>저장 및 게시로 이동</button>
            </>}
            <button className="link" disabled={!!busy} onClick={()=>tab(3)}>배치 다시 편집</button>
          </>}
          {step===5 && complete && <Publish canvasRef={canvasRef} caption={caption} setCaption={setCaption} enabled={!!person&&!busy}/>}
          {step<4 && <button className="secondary" onClick={()=>tab(step+1)}>{step===3?'최종 포스터 만들기':'다음 · '+tabs[step+1]}</button>}
        </div>
      </div>
    </div>
  </section>
}
