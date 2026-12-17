// A real phone-sized viewport also constrains fixed sheets, teleports and the WebGL camera.
export function mountPhonePreview() {
  const frame = document.createElement('iframe')
  frame.title = '智晤圆桌手机预览'
  frame.src = location.href
  frame.className = 'phone-preview'
  const root = document.getElementById('app')!
  root.className = 'preview-background'

  const fit = () => {
    const gap = innerWidth > 480 && innerHeight > 680 ? 32 : 0
    const scale = Math.min(1, innerWidth / 390, (innerHeight - gap) / 844)
    frame.style.transform = 'scale(' + scale + ')'
  }
  fit()
  window.addEventListener('resize', fit)

  // Mirror client-side navigation without adding a second browser history entry.
  frame.addEventListener('load', () => {
    const child = frame.contentWindow!
    const sync = () => {
      document.title = child.document.title
      if (location.hash !== child.location.hash) history.replaceState(null, '', child.location.href)
    }
    sync()
    child.addEventListener('hashchange', sync)
    const observer = new MutationObserver(sync)
    observer.observe(child.document.querySelector('title')!, { childList: true })
    child.addEventListener('pagehide', () => observer.disconnect(), { once: true })
  })
  root.appendChild(frame)
  window.addEventListener('hashchange', () => {
    const child = frame.contentWindow!
    if (child.location.hash !== location.hash) child.location.replace(location.href)
  })
}
