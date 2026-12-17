export const W = 1080, H = 1350
export const initial = {
  person: { x: 680, y: 820, w: 820, rotation: 0, yaw: 0, pitch: 0 },
  title: { x: 430, y: 294, w: 730, rotation: 0 },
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
    const scale=1+.85/Math.max(1,Math.hypot(t.x-cx,t.y-cy))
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

export function withPhone(person,screen,points) {
  if(!person||!screen||points.length!==4) return person
  const out=canvas(person.width,person.height),ctx=out.getContext('2d')
  ctx.drawImage(person,0,0)
  quad(ctx,screen,points)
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

export function render(c,{layers,person,logo,title,bg,name,cta,headline,color,shadow}) {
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
  const footer=ctx.createLinearGradient(0,H-300,0,H)
  footer.addColorStop(0,'#08152600')
  footer.addColorStop(1,'#081526ed')
  ctx.fillStyle=footer
  ctx.fillRect(0,H-300,W,300)
  paintLayer(ctx,logo,layers.logo,12)
  if(title) paintLayer(ctx,title,layers.title,14)
  else {
    ctx.save()
    const t=layers.title
    ctx.translate(t.x,t.y)
    ctx.rotate(t.rotation*Math.PI/180)
    ctx.fillStyle='white'
    ctx.font='900 '+Math.round(t.w/8)+'px sans-serif'
    ctx.textAlign='center'
    const lines=headline.split('\n')
    lines.forEach((line,i)=>ctx.fillText(line,0,(i-(lines.length-1)/2)*t.w/6,t.w))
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
