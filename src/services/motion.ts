import gsap from 'gsap'
import type { ObjectDirective, TransitionProps } from 'vue'

export const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
const running = new WeakMap<Element, gsap.core.Animation>()

function reset(el: Element) {
  running.get(el)?.revert()
  running.delete(el)
}

// Restore the original inline styles so responsive positioning stays in CSS.
function track(el: Element, tween: gsap.core.Animation, done?: () => void) {
  running.set(el, tween)
  tween.eventCallback('onComplete', () => {
    reset(el)
    done?.()
  })
}

function transition(offset: (el: HTMLElement) => gsap.TweenVars): TransitionProps {
  return {
    css: false,
    onEnter(el, done) {
      if (reducedMotion.matches) return done()
      track(el, gsap.from(el, {
        ...offset(el as HTMLElement), opacity: 0, duration: 0.29, ease: 'power3.out',
      }), done)
    },
    // On reversal, leave from the current frame instead of jumping to fully open.
    onEnterCancelled(el) {
      running.get(el)?.kill()
    },
    onLeave(el, done) {
      if (reducedMotion.matches) return done()
      const node = el as HTMLElement
      node.inert = true
      track(el, gsap.to(el, {
        ...offset(node), opacity: 0, duration: 0.16, ease: 'power2.inOut',
      }), done)
    },
    onLeaveCancelled(el) {
      reset(el)
      el.removeAttribute('inert')
    },
  }
}

export const menuMotion = transition(el => el.style.bottom
  ? { y: 6, scale: 0.96, transformOrigin: '50% 100%' }
  : { y: -6, scale: 0.96 })
export const contextMotion = transition(() => ({ y: -10 }))
export const sheetMotion = transition(el =>
  el.classList.contains('role-inspector-drawer') && window.matchMedia('(min-width: 768px)').matches
    ? { x: 28 } : { y: 28 })
export const expandMotion = transition(() => ({ height: 0, overflow: 'hidden' }))

const previousHeight = new WeakMap<HTMLElement, number>()

function reveal(el: HTMLElement) {
  reset(el)
  if (reducedMotion.matches) return
  // Bound the stagger even for long meeting histories.
  const items = Array.from(el.children).slice(0, 6)
  if (!items.length) return
  const height = previousHeight.get(el)
  previousHeight.delete(el)
  const timeline = gsap.timeline()
  if (height && height !== el.offsetHeight) {
    timeline.from(el, { height, duration: 0.3, ease: 'power3.out' })
  }
  timeline.from(items, {
    y: 9, opacity: 0, duration: 0.27, stagger: 0.028, ease: 'power3.out',
  }, 0)
  track(el, timeline)
}

export const vReveal: ObjectDirective<HTMLElement> = {
  mounted: reveal,
  beforeUpdate(el, { value, oldValue, modifiers }) {
    if (modifiers.resize && value !== oldValue && !reducedMotion.matches) {
      previousHeight.set(el, el.offsetHeight)
    }
  },
  updated(el, { value, oldValue }) {
    if (value !== oldValue) reveal(el)
  },
  beforeUnmount: reset,
}

function press(event: Event) {
  const el = event.currentTarget as HTMLElement
  reset(el)
  if (reducedMotion.matches) return
  track(el, gsap.from(el, {
    scale: el.offsetWidth > 160 ? 0.98 : 0.93, duration: 0.3, ease: 'back.out(1.6)',
  }))
}

export const vPress: ObjectDirective<HTMLElement> = {
  mounted(el) {
    el.addEventListener('click', press)
  },
  beforeUnmount(el) {
    el.removeEventListener('click', press)
    reset(el)
  },
}
