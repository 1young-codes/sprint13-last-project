// 경계 안팎의 색으로 원본에서 배경이 섞인 비율을 추정한다.
// 밝기만으로 지우면 흰 셔츠와 휴대폰 테두리까지 사라질 수 있다.
export function refineMatte({width, height, data}, mask) {
  const clamp = n => Math.max(0, Math.min(1, n))
  const radius = Math.max(3, Math.round(Math.max(width, height) / 128))
  const source = data.slice()
  const index = (x,y) => Math.max(0,Math.min(height-1,y))*width + Math.max(0,Math.min(width-1,x))
  const alpha = (x,y) => mask[4*index(x,y)+3] / 255
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const i=4*(y*width+x)
    const a=mask[i+3]/255
    const dx=alpha(x+radius,y)-alpha(x-radius,y)
    const dy=alpha(x,y+radius)-alpha(x,y-radius)
    const length=Math.hypot(dx,dy)
    data[i+3]=source[i+3]*a
    if (length<.5) continue

    const u=Math.round(radius*dx/length), v=Math.round(radius*dy/length)
    const inside=4*index(x+u,y+v), outside=4*index(x-u,y-v)
    if (mask[inside+3]<235 || mask[outside+3]>20) continue
    // 바깥 표본에 잔머리가 걸리면 그 뒤의 배경을 사용한다.
    const far=4*index(x-2*u,y-2*v)
    const bg=mask[far+3]<15?far:outside
    let contrast=0, distance=0
    for (let c=0;c<3;c++) {
      const diff=source[inside+c]-source[bg+c]
      contrast+=diff*diff
      distance+=(source[i+c]-source[bg+c])**2
    }
    if (contrast<900) continue
    // 색의 방향만 비교하면 살구색 귀가 회색 배경과 같은 밝기일 때 구멍이 난다.
    const amount=clamp(Math.sqrt(distance/contrast))
    let residual=0
    for(let c=0;c<3;c++){
      const estimate=source[bg+c]+amount*(source[inside+c]-source[bg+c])
      residual+=(source[i+c]-estimate)**2
    }
    const confidence=clamp((1600-residual)/1200)
    const weight=clamp((contrast-900)/3600)*clamp(length)*confidence
    // 원본과 가까운 불투명 영역은 그대로 두고 경계에서만 배경색을 뺀다.
    const coverage=clamp((amount-.09)/.86)
    const refined=a+(coverage-a)*weight
    data[i+3]=source[i+3]*refined
    if (amount>=.98 || !data[i+3]) continue
    for (let c=0;c<3;c++) {
      const clean=source[bg+c]+(source[i+c]-source[bg+c])/Math.max(.25,amount)
      data[i+c]=source[i+c]+(clean-source[i+c])*weight
    }
  }
}
