// 사진을 파일로 저장한다. 서버 주소가 화면 주소와 달라 <a download>만으로는 안 되므로 받아서 저장한다.
// 돌려주는 값: true(저장함) 또는 false(못 받음)
export async function downloadImage(imageUrl, fileName, prepare = blob => blob) {
  try {
    const response = await fetch(imageUrl)
    if (!response.ok) return false
    const url = URL.createObjectURL(await prepare(await response.blob()))
    const link = document.createElement('a')
    link.href = url
    link.download = fileName
    document.body.append(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
    return true
  } catch {
    return false
  }
}
