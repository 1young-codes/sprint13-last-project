export const W = 1080, H = 1350
export const initial = {
  person: { x: 680, y: 820, w: 820, rotation: 0, yaw: 0, pitch: 0 },
  title: { x: 430, y: 240, w: 730, rotation: 0 },
  logo: { x: 133, y: 108, w: 155, rotation: 0 },
}
export function canvas(width, height) {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  return c
}
export async function loadImage(source) {
  const img = new Image()
  img.crossOrigin = 'anonymous'
  const url = typeof source === 'string' ? source : URL.createObjectURL(source)
  try {
    img.src = url
    await img.decode()
    const scale = Math.min(1, 2048 / Math.max(img.width, img.height))
    const c = canvas(Math.round(img.width * scale), Math.round(img.height * scale))
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height)
    return c
  } finally {
    if (typeof source !== 'string') URL.revokeObjectURL(url)
  }
}

// 같은 세 꼭짓점에 대응하는 두 삼각형 사이의 아핀 변환
export function triangle(ctx, image, [a,b,c], [p,q,r]) {
  const u=b.x-a.x, v=b.y-a.y, w=c.x-a.x, h=c.y-a.y
  const det=u*h-v*w
  if (Math.abs(det)<.001) return
  const coef = k => [((q[k]-p[k])*h-(r[k]-p[k])*v)/det, ((r[k]-p[k])*u-(q[k]-p[k])*w)/det]
  const [xx,xy]=coef('x'), [yx,yy]=coef('y')
  ctx.save()
  ctx.beginPath()
  const cx=(p.x+q.x+r.x)/3, cy=(p.y+q.y+r.y)/3
  for (const t of [p,q,r]) {
    const scale=1+2.5/Math.max(1,Math.hypot(t.x-cx,t.y-cy))
    ctx.lineTo(cx+(t.x-cx)*scale,cy+(t.y-cy)*scale)
  }
  ctx.closePath()
  ctx.clip()
  ctx.transform(xx,yx,xy,yy,p.x-xx*a.x-xy*a.y,p.y-yx*a.x-yy*a.y)
  ctx.drawImage(image,0,0)
  ctx.restore()
}

export function project(point, layer, image) {
  const rad = Math.PI / 180
  const x=(point.x-image.width/2)*layer.w/image.width
  const y=(point.y-image.height/2)*layer.w/image.width
  const a=(layer.yaw||0)*rad,b=(layer.pitch||0)*rad,t=layer.rotation*rad
  const z=-x*Math.sin(a)
  const scale=2200/(2200-z*Math.cos(b)-y*Math.sin(b))
  const u=x*Math.cos(a)*scale, v=(y*Math.cos(b)-z*Math.sin(b))*scale
  return {x:layer.x+u*Math.cos(t)-v*Math.sin(t),y:layer.y+u*Math.sin(t)+v*Math.cos(t)}
}

export function quad(ctx,image,corners,divisions=8) {
  const [a,b,c,d]=corners
  const mix=(p,q,t)=>({x:p.x+(q.x-p.x)*t,y:p.y+(q.y-p.y)*t})
  const grid=(i,j)=>{
    const x=i/divisions,y=j/divisions
    return [{x:x*image.width,y:y*image.height},mix(mix(a,b,x),mix(d,c,x),y)]
  }
  for(let i=0;i<divisions;i++) for(let j=0;j<divisions;j++) {
    const cells=[grid(i,j),grid(i+1,j),grid(i+1,j+1),grid(i,j+1)]
    for(const ids of [[0,1,2],[0,2,3]]) triangle(ctx,image,ids.map(k=>cells[k][0]),ids.map(k=>cells[k][1]))
  }
}

// 단색 휴대폰 화면 후보 중 세로로 길고 직사각형을 채우는 영역을 찾는다.
export function detectPhone({data,width,height}) {
  const visited=new Uint8Array(width*height), queue=new Int32Array(visited.length)
  const dark=i=>data[i*4+3]>180 && Math.max(data[i*4],data[i*4+1],data[i*4+2])<55
  let best=0,points=[]
  for(let i=Math.floor(height*.28)*width;i<visited.length;i++) {
    if(visited[i]||!dark(i)) continue
    let left=width,right=0,top=height,bottom=0,n=1
    visited[i]=1
    queue[0]=i
    for(let j=0;j<n;j++) {
      const k=queue[j], x=k%width,y=Math.floor(k/width)
      left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y)
      for(const v of [x?k-1:k,x+1<width?k+1:k,k-width,k+width]){
        if(v<0||v>=visited.length||visited[v]||!dark(v)) continue
        visited[v]=1;queue[n++]=v
      }
    }
    const w=right-left+1,h=bottom-top+1
    if(w<width*.045||w>width*.37||h<height*.09||h/w<1.45||h/w>2.95||n/(w*h)<.72||n<=best) continue
    best=n
    // 모서리가 둥근 화면에서 가장자리 대신 양 끝의 안쪽 행을 사용한다.
    function edges(y){
      let a=right,b=left
      for(let x=left;x<=right;x++) if(dark(y*width+x)){a=Math.min(a,x);b=Math.max(b,x)}
      return [a+1,b-1]
    }
    const dy=Math.round(h*.1),[a,b]=edges(top+dy),[d,c]=edges(bottom-dy)
    points=[{x:a,y:top+1},{x:b,y:top+1},{x:c,y:bottom-1},{x:d,y:bottom-1}]
  }
  return points
}

export function validPhone(points) {
  return points.length===4 && points.every((a,i)=>{
    const b=points[(i+1)%4],c=points[(i+2)%4]
    return (b.x-a.x)*(c.y-b.y)-(b.y-a.y)*(c.x-b.x)>16
  })
}

export const phoneDefault={x:50,y:50,w:78,rotation:0}

const boundsCache = new WeakMap()
function logoBounds(logo) {
  if(boundsCache.has(logo)) return boundsCache.get(logo)
  const {width,height}=logo
  const {data}=logo.getContext('2d').getImageData(0,0,width,height)
  let left=width,top=height,right=0,bottom=0
  for(let i=3;i<data.length;i+=4) if(data[i]>32){
    const x=(i>>2)%width,y=Math.floor((i>>2)/width)
    left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y)
  }
  const rect=right<left?{x:0,y:0,width,height}:{x:left,y:top,width:right-left+1,height:bottom-top+1}
  boundsCache.set(logo,rect)
  return rect
}

export function phoneOverlay(person,screen,points,logo=null,layout=phoneDefault,light=false) {
  if(!person||(!screen&&!logo)||!validPhone(points)) return null
  const out=canvas(person.width,person.height),ctx=out.getContext('2d')
  const length=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
  const w=480,h=Math.round(w*Math.max(.5,Math.min(4,length(points[0],points[3])/length(points[0],points[1]))))
  const glass=canvas(w,h),g=glass.getContext('2d')
  g.beginPath()
  g.roundRect(0,0,w,h,w*.12)
  g.clip()
  g.fillStyle=light?'#f6f9ff':'#0a1221'
  g.fillRect(0,0,w,h)
  if(screen) g.drawImage(screen,0,0,w,h)
  if(logo) {
    const {x,y,width,height}=logoBounds(logo)
    const size=w*layout.w/100,scale=size/Math.max(width,height)
    g.save()
    g.translate(w*layout.x/100,h*layout.y/100)
    g.rotate(layout.rotation*Math.PI/180)
    g.shadowColor='#08163055';g.shadowBlur=10
    g.drawImage(logo,x,y,width,height,-width*scale/2,-height*scale/2,width*scale,height*scale)
    g.restore()
  }
  const gloss=g.createLinearGradient(0,0,w,h*.74)
  gloss.addColorStop(0,'#ffffff30');gloss.addColorStop(.52,'#ffffff06');gloss.addColorStop(1,'#060c2212')
  g.fillStyle=gloss;g.fillRect(0,0,w,h)
  // 평행한 화면은 한 번에 그려서 흰 바탕에 삼각형 이음새가 생기지 않게 한다.
  const [a,b,c,d]=points
  if(Math.hypot(c.x-b.x-d.x+a.x,c.y-b.y-d.y+a.y)<3) {
    ctx.transform((b.x-a.x)/w,(b.y-a.y)/w,(d.x-a.x)/h,(d.y-a.y)/h,a.x,a.y)
    ctx.imageSmoothingQuality='high'
    ctx.drawImage(glass,0,0)
  } else {
    quad(ctx,glass,points,3)
  }
  return out
}

function paintLayer(ctx, image, layer, shadow) {
  if (!image) return
  ctx.save()
  const w=layer.w,h=w*image.height/image.width
  if(layer.yaw||layer.pitch) {
    const points=[[0,0],[image.width,0],[image.width,image.height],[0,image.height]]
      .map(([x,y])=>project({x,y},layer,image))
    const surface=canvas(W,H)
    quad(surface.getContext('2d'),image,points)
    ctx.shadowColor='#00132e88'
    ctx.shadowBlur=shadow
    ctx.drawImage(surface,0,0)
  } else {
    ctx.translate(layer.x,layer.y)
    ctx.rotate(layer.rotation*Math.PI/180)
    ctx.shadowColor='#00132e88'
    ctx.shadowOffsetY=shadow/3
    ctx.shadowBlur=shadow
    ctx.drawImage(image,-w/2,-h/2,w,h)
  }
  ctx.restore()
}

export function renderScene(c,{layers,person,bg,color,shadow}) {
  const ctx=c.getContext('2d')
  ctx.save()
  const grad=ctx.createLinearGradient(0,0,W,H)
  grad.addColorStop(0,color)
  grad.addColorStop(1,'#071323')
  ctx.fillStyle=grad
  ctx.fillRect(0,0,W,H)
  if(bg){
    const s=Math.max(W/bg.width,H/bg.height)
    ctx.drawImage(bg,(W-bg.width*s)/2,(H-bg.height*s)/2,bg.width*s,bg.height*s)
  }
  paintLayer(ctx,person,layers.person,shadow)
  ctx.restore()
}

export function render(c,design,finished=null) {
  const {layers,logo,title,name,cta,headline}=design
  const ctx=c.getContext('2d')
  if(finished) ctx.drawImage(finished,0,0,W,H)
  else renderScene(c,design)
  ctx.save()
  paintLayer(ctx,design.display,layers.person,0)
  const footer=ctx.createLinearGradient(0,H-300,0,H)
  footer.addColorStop(0,'#08152600')
  footer.addColorStop(1,'#081526ed')
  ctx.fillStyle=footer
  ctx.fillRect(0,H-300,W,300)
  paintLayer(ctx,logo,layers.logo,12)
  if(title) paintLayer(ctx,title,layers.title,22)
  else {
    ctx.save()
    const t=layers.title
    ctx.translate(t.x,t.y)
    ctx.rotate(t.rotation*Math.PI/180)
    ctx.fillStyle='white'
    ctx.shadowColor='#071428e6';ctx.shadowBlur=15;ctx.shadowOffsetY=4
    ctx.strokeStyle='#101c3866';ctx.lineWidth=Math.max(2,t.w/130);ctx.lineJoin='round'
    ctx.font='900 '+Math.round(t.w/8)+'px sans-serif'
    ctx.textAlign='center'
    const lines=headline.split('\n')
    lines.forEach((line,i)=>{
      const y=(i-(lines.length-1)/2)*t.w/6
      ctx.strokeText(line,0,y,t.w)
      ctx.fillText(line,0,y,t.w)
    })
    ctx.restore()
  }
  ctx.fillStyle='#fff'
  ctx.font='bold 48px sans-serif'
  ctx.fillText(name,58,H-70,555)
  if(cta){
    ctx.font='bold 32px sans-serif'
    ctx.textAlign='right'
    ctx.fillText(cta,W-58,H-70,375)
  }
  ctx.restore()
}
