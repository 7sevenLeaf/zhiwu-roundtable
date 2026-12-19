<script setup lang="ts">
import { onMounted, onUnmounted, ref, watch } from 'vue'

/**
 * String Tie Envelope Hero:
 * A closing envelope with a white paper flap, two blue paper buttons with metal
 * grommets, and a physics-simulated cord that winds itself shut in a figure-eight
 * as you scroll it into view. Tap either button to unwind the cord, fold back the
 * flap, and slide out the executive conclusion note. Drag or brush past the loose
 * cord with a finger or pointer.
 */

export type Pt = { x: number; y: number }
export type Box = { left: number; top: number; right: number; bottom: number }
export interface EnvelopeNote {
  kicker?: string
  text?: string
  cta?: string
  badges?: string[]
  hint?: string
}

const props = withDefaults(defineProps<{
  titleId?: string
  meta?: string[]
  title?: string
  titleAccent?: string
  topic?: string
  note?: EnvelopeNote
  paper?: string
  ink?: string
  bodyInk?: string
  accent?: string
  cord?: string
  grain?: number
  defaultOpen?: boolean
}>(), {
  titleId: 'result-title',
  meta: () => ['智晤圆桌', '访谈结案', '行动建议'],
  title: '访谈',
  titleAccent: '结果',
  topic: '',
  note: () => ({
    kicker: '核心共识与首步行动',
    text: '先挑出最容易验证的一小步去做，有新进展时，随时再回来开启下一场圆桌。',
    cta: '阅读行动建议',
    badges: [],
    hint: '点击蓝扣拆阅结案摘要 · 可拖拽蓝绳',
  }),
  paper: '#ffffff',
  ink: '#0d1115',
  bodyInk: '#eef0f3',
  accent: '#0071e3',
  cord: '#1e6de8',
  grain: 0.45,
  defaultOpen: false,
})

const emit = defineEmits<{
  toggle: [open: boolean]
  export: []
  action: []
}>()

const uid = `stt${Math.random().toString(36).slice(2, 8)}`
const SEGMENTS = 96

const hash = (n: number): number => {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453
  return s - Math.floor(s)
}
const round = (v: number): number => Math.round(v * 100) / 100
const clamp01 = (v: number): number => (v > 0 ? (v < 1 ? v : 1) : 0)

function polyLength(pts: Pt[]): number {
  let l = 0
  for (let i = 1; i < pts.length; i++) l += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y)
  return l
}

function resample(pts: Pt[], n: number): Pt[] {
  const segs = Math.max(1, Math.floor(n) || 1)
  if (!pts.length) return []
  if (pts.length === 1) return Array.from({ length: segs + 1 }, () => ({ ...pts[0] }))
  const total = polyLength(pts)
  const out: Pt[] = [{ ...pts[0] }]
  let j = 1
  let acc = 0
  for (let i = 1; i < segs; i++) {
    const want = (total * i) / segs
    while (j < pts.length - 1 && acc + Math.hypot(pts[j].x - pts[j - 1].x, pts[j].y - pts[j - 1].y) < want) {
      acc += Math.hypot(pts[j].x - pts[j - 1].x, pts[j].y - pts[j - 1].y)
      j++
    }
    const a = pts[j - 1]
    const b = pts[j]
    const l = Math.hypot(b.x - a.x, b.y - a.y) || 1
    const t = Math.min(1, Math.max(0, (want - acc) / l))
    out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t })
  }
  out.push({ ...pts[pts.length - 1] })
  return out
}

function tiePath(top: Pt, bottom: Pt, rho: number, tail: number, step = 4): Pt[] {
  const dx = bottom.x - top.x
  const dy = bottom.y - top.y
  const D = Math.hypot(dx, dy) || 1
  const u = { x: dx / D, y: dy / D }
  const v = { x: u.y, y: -u.x }
  const r = Math.max(1, Math.min(rho, D * 0.42))
  const at = (c: Pt, rad: number, th: number): Pt => ({
    x: c.x + rad * (Math.cos(th) * u.x + Math.sin(th) * v.x),
    y: c.y + rad * (Math.cos(th) * u.y + Math.sin(th) * v.y),
  })
  const pts: Pt[] = [{ ...bottom }]
  const arc = (c: Pt, rad: number, a0: number, a1: number) => {
    const n = Math.max(2, Math.ceil((Math.abs(a1 - a0) * rad) / step))
    for (let i = 1; i <= n; i++) pts.push(at(c, rad, a0 + ((a1 - a0) * i) / n))
  }
  const line = (b: Pt) => {
    const a = pts[pts.length - 1]
    const n = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / step))
    for (let i = 1; i <= n; i++) pts.push({ x: a.x + ((b.x - a.x) * i) / n, y: a.y + ((b.y - a.y) * i) / n })
  }
  const tan = (rad: number) => Math.acos(Math.min(1, rad / (D / 2)))
  const PI = Math.PI
  const r1 = r
  const r2 = r * 1.16
  const a1 = tan(r1)
  const a2 = tan(r2)
  line(at(bottom, r1, -PI / 2))
  arc(bottom, r1, -PI / 2, PI - a1)
  line(at(top, r1, -a1))
  arc(top, r1, -a1, a1 - 2 * PI)
  line(at(bottom, r2, -PI + a2))
  arc(bottom, r2, -PI + a2, PI - a2)
  line(at(top, r2, -a2))
  arc(top, r2, -a2, -1.25 * PI)
  const end = pts[pts.length - 1]
  const out = at(top, r2 + tail * 0.5, -1.32 * PI)
  const tip = {
    x: out.x + (v.x * 0.85 - u.x * 0.35) * tail * 0.6,
    y: out.y + (v.y * 0.85 - u.y * 0.35) * tail * 0.6,
  }
  const n = Math.max(2, Math.ceil(tail / step))
  for (let i = 1; i <= n; i++) {
    const t = i / n
    const m = 1 - t
    pts.push({
      x: m * m * end.x + 2 * m * t * out.x + t * t * tip.x,
      y: m * m * end.y + 2 * m * t * out.y + t * t * tip.y,
    })
  }
  return pts
}

function restPath(anchor: Pt, length: number, size: number, box: Box, angle = 1.4, seed = 2, step = 3): Pt[] {
  const pts: Pt[] = [{ ...anchor }]
  const L = Math.max(0, length)
  const b = size * 0.75
  const a = size * 0.26
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  const clampIn = (p: Pt): Pt => ({
    x: Math.min(box.right, Math.max(box.left, p.x)),
    y: Math.min(box.bottom, Math.max(box.top, p.y)),
  })
  let t = 0
  let len = 0
  let prev: Pt = { ...anchor }
  let guard = 0
  while (len < L && guard++ < 20000) {
    t += step / Math.max(1, Math.hypot(a, b))
    const wob = 1 + (hash(Math.floor(t / 6.283) * 3.1 + seed) - 0.5) * 0.5
    const bend = Math.sin(t * 0.18 + seed) * 0.28
    const lx = a * t - b * wob * Math.sin(t)
    const ly = b * wob * (1 - Math.cos(t)) * 0.8
    const cb = Math.cos(bend)
    const sb = Math.sin(bend)
    const rx = lx * cb - ly * sb
    const ry = lx * sb + ly * cb
    const p = clampIn({ x: anchor.x + rx * c - ry * s, y: anchor.y + rx * s + ry * c })
    const d = Math.hypot(p.x - prev.x, p.y - prev.y)
    if (d < 0.01) continue
    if (len + d > L) {
      const k = (L - len) / d
      pts.push({ x: prev.x + (p.x - prev.x) * k, y: prev.y + (p.y - prev.y) * k })
      len = L
      break
    }
    pts.push(p)
    len += d
    prev = p
  }
  while (len < L - 0.01 && guard++ < 40000) {
    const p = clampIn({ x: prev.x - Math.min(step, L - len), y: prev.y })
    const d = Math.hypot(p.x - prev.x, p.y - prev.y)
    if (d < 0.01) break
    pts.push(p)
    len += d
    prev = p
  }
  return pts
}

function smoothPath(xs: ArrayLike<number>, ys: ArrayLike<number>): string {
  const n = Math.min(xs.length, ys.length)
  if (n < 2) return ''
  let d = `M${round(xs[0])} ${round(ys[0])}`
  for (let i = 1; i < n - 1; i++) {
    d += `Q${round(xs[i])} ${round(ys[i])} ${round((xs[i] + xs[i + 1]) / 2)} ${round((ys[i] + ys[i + 1]) / 2)}`
  }
  return `${d}L${round(xs[n - 1])} ${round(ys[n - 1])}`
}

function scrollProgress(top: number, height: number, viewport: number): number {
  if (!(viewport > 0) || !Number.isFinite(top)) return 1
  const span = Math.max(1, Math.min(Number.isFinite(height) && height > 0 ? height : viewport, viewport) * 0.65)
  return clamp01((viewport - top) / span)
}

function stepWind(wind: number, target: number, dt: number, rate: number): number {
  const want = (target - wind) * (1 - Math.exp(-Math.max(0, dt) * 5))
  const cap = Math.max(0, rate) * Math.max(0, dt)
  const next = wind + Math.max(-cap, Math.min(cap, want))
  return Math.abs(target - next) < 0.0005 ? target : clamp01(next)
}

interface Rope {
  x: Float64Array
  y: Float64Array
  px: Float64Array
  py: Float64Array
  seg: number
}

function makeRope(pts: Pt[]): Rope {
  const n = pts.length
  const x = new Float64Array(n)
  const y = new Float64Array(n)
  pts.forEach((p, i) => {
    x[i] = p.x
    y[i] = p.y
  })
  return { x, y, px: Float64Array.from(x), py: Float64Array.from(y), seg: n > 1 ? polyLength(pts) / (n - 1) : 0 }
}

function stepRope(
  r: Rope,
  tied: Pt[],
  rest: Pt[],
  locked: number,
  attract: number,
  drag: { i: number; x: number; y: number } | null = null,
  iterations = 12,
) {
  const n = r.x.length
  const lockN = Math.max(1, Math.min(n, Math.floor(locked)))
  const pinned = (i: number) => i < lockN || (drag !== null && drag.i === i)
  for (let i = 0; i < n; i++) {
    if (drag && drag.i === i) {
      r.px[i] = r.x[i]
      r.py[i] = r.y[i]
      r.x[i] = drag.x
      r.y[i] = drag.y
    } else if (i < lockN) {
      const t = tied[i]
      r.px[i] = r.x[i]
      r.py[i] = r.y[i]
      if (t) {
        const k = i === 0 ? 1 : 0.24
        r.x[i] += (t.x - r.x[i]) * k
        r.y[i] += (t.y - r.y[i]) * k
      }
    } else {
      const vx = (r.x[i] - r.px[i]) * 0.9
      const vy = (r.y[i] - r.py[i]) * 0.9
      r.px[i] = r.x[i]
      r.py[i] = r.y[i]
      r.x[i] += vx
      r.y[i] += vy
      const q = rest[i]
      if (q && attract > 0) {
        r.x[i] += (q.x - r.x[i]) * attract
        r.y[i] += (q.y - r.y[i]) * attract
      }
    }
  }
  const seg = r.seg
  for (let k = 0; k < iterations; k++) {
    for (let i = 0; i < n - 1; i++) {
      const a = pinned(i)
      const b = pinned(i + 1)
      if (a && b) continue
      const dx = r.x[i + 1] - r.x[i]
      const dy = r.y[i + 1] - r.y[i]
      const d = Math.hypot(dx, dy) || 1e-6
      const diff = (d - seg) / d
      if (a) {
        r.x[i + 1] -= dx * diff
        r.y[i + 1] -= dy * diff
      } else if (b) {
        r.x[i] += dx * diff
        r.y[i] += dy * diff
      } else {
        r.x[i] += dx * diff * 0.5
        r.y[i] += dy * diff * 0.5
        r.x[i + 1] -= dx * diff * 0.5
        r.y[i + 1] -= dy * diff * 0.5
      }
    }
  }
}

function nearestFree(r: Rope, x: number, y: number, locked: number, reach: number): number {
  let best = -1
  let bd = reach * reach
  for (let i = Math.max(1, Math.floor(locked)); i < r.x.length; i++) {
    const d = (r.x[i] - x) ** 2 + (r.y[i] - y) ** 2
    if (d < bd) {
      bd = d
      best = i
    }
  }
  return best
}

const rootRef = ref<HTMLElement | null>(null)
const topRef = ref<HTMLButtonElement | null>(null)
const botRef = ref<HTMLButtonElement | null>(null)
const spinTopRef = ref<HTMLSpanElement | null>(null)
const spinBotRef = ref<HTMLSpanElement | null>(null)
const flapRef = ref<HTMLDivElement | null>(null)
const letterRef = ref<HTMLDivElement | null>(null)
const cordRef = ref<SVGSVGElement | null>(null)
const shadowRef = ref<SVGPathElement | null>(null)
const bodyRef = ref<SVGPathElement | null>(null)
const twistRef = ref<SVGPathElement | null>(null)
const hitRef = ref<SVGPathElement | null>(null)
const tipRef = ref<SVGLineElement | null>(null)

const seen = ref(false)
const open = ref(props.defaultOpen)
const loose = ref(true)

const sim = {
  rope: null as Rope | null,
  tied: [] as Pt[],
  rest: [] as Pt[],
  w: 0,
  h: 0,
  scale: 1,
  cordW: 3,
  wind: 0,
  intent: (props.defaultOpen ? 'open' : 'sealed') as 'open' | 'sealed',
  fast: false,
  attract: 0.05,
  drag: null as { i: number; x: number; y: number; id: number } | null,
  seenAt: 0,
  holdUntil: 0,
  acc: 0,
  last: 0,
  raf: 0,
  visible: false,
  reduced: false,
  loose: true,
  open: props.defaultOpen,
  ptr: null as { x: number; y: number; vx: number; vy: number } | null,
}

function draw() {
  const r = sim.rope
  if (!r) return
  const d = smoothPath(r.x, r.y)
  shadowRef.value?.setAttribute('d', d)
  bodyRef.value?.setAttribute('d', d)
  twistRef.value?.setAttribute('d', d)
  const hitStart = Math.min(r.x.length - 2, 14)
  const hitD = sim.open && hitStart > 0
    ? smoothPath(r.x.subarray(hitStart), r.y.subarray(hitStart))
    : ''
  hitRef.value?.setAttribute('d', hitD)
  const n = r.x.length
  const tip = tipRef.value
  if (tip && n > 2) {
    const ex = r.x[n - 1]
    const ey = r.y[n - 1]
    const dx = ex - r.x[n - 3]
    const dy = ey - r.y[n - 3]
    const l = Math.hypot(dx, dy) || 1
    const len = sim.cordW * 3.4
    tip.setAttribute('x1', String(round(ex - (dx / l) * len)))
    tip.setAttribute('y1', String(round(ey - (dy / l) * len)))
    tip.setAttribute('x2', String(round(ex)))
    tip.setAttribute('y2', String(round(ey)))
  }
  const w = sim.cordW
  bodyRef.value?.setAttribute('stroke-width', String(w))
  shadowRef.value?.setAttribute('stroke-width', String(w + 1.2))
  twistRef.value?.setAttribute('stroke-width', String(round(w * 0.42)))
  twistRef.value?.setAttribute('stroke-dasharray', `${round(w * 0.9)} ${round(w * 1.25)}`)
  tip?.setAttribute('stroke-width', String(round(w * 1.55)))
}

function measure() {
  const root = rootRef.value
  const t = topRef.value
  const b = botRef.value
  const flap = flapRef.value
  if (!root || !t || !b || !flap) return
  const rr = root.getBoundingClientRect()
  sim.scale = (root.offsetWidth ? rr.width / root.offsetWidth : 1) || 1
  const local = (el: Element): Pt => {
    const q = el.getBoundingClientRect()
    return { x: (q.left + q.width / 2 - rr.left) / sim.scale, y: (q.top + q.height / 2 - rr.top) / sim.scale }
  }
  const top = local(t)
  const bottom = local(b)
  const r = t.offsetWidth / 2
  sim.w = root.offsetWidth
  sim.h = root.offsetHeight
  sim.cordW = Math.max(2.2, Math.min(3.4, r * 0.04))
  const seam = flap.offsetHeight
  const tiedRaw = tiePath(top, bottom, r * 0.4, r * 0.95)
  const L = polyLength(tiedRaw)
  sim.tied = resample(tiedRaw, SEGMENTS)
  const pad = Math.max(10, r * 0.2)
  const box = { left: pad, top: seam + pad, right: sim.w - pad, bottom: Math.max(seam + pad + 36, sim.h - pad) }
  const narrow = sim.w < 640
  sim.rest = resample(restPath(bottom, L, r * (narrow ? 0.42 : 0.56), box, narrow ? 0.58 : 1.18, 2), SEGMENTS)
  if (cordRef.value) {
    cordRef.value.setAttribute('viewBox', `0 0 ${sim.w} ${sim.h}`)
    cordRef.value.setAttribute('width', String(sim.w))
    cordRef.value.setAttribute('height', String(sim.h))
  }
  if (!sim.rope || sim.rope.x.length !== sim.tied.length) {
    sim.rope = makeRope(sim.wind > 0.5 ? sim.tied : sim.rest)
  } else {
    sim.rope.seg = L / SEGMENTS
    const k = Math.floor(sim.wind * (SEGMENTS + 1))
    for (let i = 0; i < sim.rope.x.length; i++) {
      const q = i < k ? sim.tied[i] : sim.rest[i]
      sim.rope.x[i] = sim.rope.px[i] = q.x
      sim.rope.y[i] = sim.rope.py[i] = q.y
    }
  }
  draw()
}

function tick(now: number) {
  sim.raf = 0
  const root = rootRef.value
  if (!root || !sim.rope) return
  const dt = Math.min(0.05, sim.last ? (now - sim.last) / 1000 : 0.016)
  sim.last = now

  const rect = root.getBoundingClientRect()
  const p = scrollProgress(rect.top, rect.height, window.innerHeight)
  const started = sim.seenAt > 0 && now - sim.seenAt > (sim.reduced ? 0 : 260)
  const target = sim.intent === 'sealed' && started && now >= sim.holdUntil ? p : 0
  sim.wind = sim.reduced ? target : stepWind(sim.wind, target, dt, sim.fast ? 1.5 : 0.85)
  if (sim.wind === target) sim.fast = false
  const locked = sim.wind * (SEGMENTS + 1)

  if (spinTopRef.value) spinTopRef.value.style.transform = `rotate(${round(sim.wind * 540)}deg)`
  if (spinBotRef.value) spinBotRef.value.style.transform = `rotate(${round(sim.wind * -200)}deg)`

  if (sim.reduced) {
    const k = Math.floor(locked)
    for (let i = 0; i < sim.rope.x.length; i++) {
      const q = i < Math.max(1, k) ? sim.tied[i] : sim.rest[i]
      sim.rope.x[i] = sim.rope.px[i] = q.x
      sim.rope.y[i] = sim.rope.py[i] = q.y
    }
  } else {
    sim.acc += dt
    while (sim.acc >= 1 / 60) {
      sim.acc -= 1 / 60
      const ptr = sim.ptr
      const freeStart = Math.max(1, Math.floor(locked))
      if (ptr && !sim.drag) {
        const reach = 46
        for (let i = freeStart; i < sim.rope.x.length; i++) {
          const dx = sim.rope.x[i] - ptr.x
          const dy = sim.rope.y[i] - ptr.y
          const d2 = dx * dx + dy * dy
          if (d2 < reach * reach) {
            const f = (1 - Math.sqrt(d2) / reach) * 0.22
            sim.rope.x[i] += ptr.vx * f
            sim.rope.y[i] += ptr.vy * f
          }
        }
        ptr.vx *= 0.6
        ptr.vy *= 0.6
      }
      stepRope(sim.rope, sim.tied, sim.rest, locked, sim.attract, sim.drag)
    }
  }
  draw()

  const isLoose = locked < SEGMENTS * 0.98
  if (isLoose !== sim.loose) {
    sim.loose = isLoose
    loose.value = isLoose
  }
  if (sim.intent === 'open' && sim.wind < 0.015 && !sim.open) {
    sim.open = true
    open.value = true
  }
  if (sim.visible) sim.raf = requestAnimationFrame(tick)
}

function wake() {
  if (!sim.raf && sim.visible) {
    sim.last = 0
    sim.raf = requestAnimationFrame(tick)
  }
}

function toggle(want?: boolean) {
  const next = want ?? sim.intent === 'sealed'
  if (next === (sim.intent === 'open')) return
  sim.fast = true
  sim.attract = 0.05
  sim.drag = null
  emit('toggle', next)
  if (next) {
    sim.intent = 'open'
  } else {
    sim.open = false
    sim.intent = 'sealed'
    sim.holdUntil = performance.now() + (sim.reduced ? 0 : 650)
    open.value = false
  }
  wake()
}

function handlePrimaryCta() {
  emit('action')
  emit('export')
}

function toLocal(e: PointerEvent) {
  const rr = rootRef.value!.getBoundingClientRect()
  return { x: (e.clientX - rr.left) / sim.scale, y: (e.clientY - rr.top) / sim.scale }
}

function onCordDown(e: PointerEvent) {
  if (!sim.rope) return
  const p = toLocal(e)
  const i = nearestFree(sim.rope, p.x, p.y, sim.wind * (SEGMENTS + 1), 30)
  if (i < 0) return
  e.preventDefault()
  ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
  sim.drag = { i, x: p.x, y: p.y, id: e.pointerId }
  sim.attract = 0
  cordRef.value?.classList.add('is-drag')
  wake()
}

function onCordMove(e: PointerEvent) {
  if (!sim.drag || sim.drag.id !== e.pointerId) return
  const p = toLocal(e)
  sim.drag.x = Math.min(sim.w - 4, Math.max(4, p.x))
  sim.drag.y = Math.min(sim.h - 4, Math.max(4, p.y))
}

function onCordUp(e: PointerEvent) {
  if (!sim.drag || sim.drag.id !== e.pointerId) return
  sim.drag = null
  cordRef.value?.classList.remove('is-drag')
}

function onRootMove(e: PointerEvent) {
  if (e.pointerType !== 'mouse') return
  const p = toLocal(e)
  const prev = sim.ptr
  const cap = (v: number) => Math.max(-14, Math.min(14, v))
  sim.ptr = { x: p.x, y: p.y, vx: prev ? cap(p.x - prev.x) : 0, vy: prev ? cap(p.y - prev.y) : 0 }
}

watch(open, (val) => {
  const el = letterRef.value
  if (!el) return
  if (val) el.removeAttribute('inert')
  else el.setAttribute('inert', '')
})

let ro: ResizeObserver | null = null
let io: IntersectionObserver | null = null

onMounted(() => {
  const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)')
  sim.reduced = Boolean(mq?.matches)
  measure()

  const root = rootRef.value
  if (root && typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(() => measure())
    ro.observe(root)
  }
  document.fonts?.ready?.then(() => measure()).catch(() => {})

  if (root && typeof IntersectionObserver !== 'undefined') {
    io = new IntersectionObserver(
      (entries) => {
        const on = entries.some((e) => e.isIntersecting)
        sim.visible = on
        if (on && !sim.seenAt) {
          sim.seenAt = performance.now()
          seen.value = true
        }
        if (on) wake()
      },
      { threshold: 0.1 },
    )
    io.observe(root)
  } else {
    sim.visible = true
    sim.seenAt = performance.now()
    seen.value = true
    wake()
  }

  if (letterRef.value && !open.value) {
    letterRef.value.setAttribute('inert', '')
  }
})

onUnmounted(() => {
  io?.disconnect()
  ro?.disconnect()
  cancelAnimationFrame(sim.raf)
  sim.raf = 0
  sim.visible = false
})
</script>

<template>
  <section
    ref="rootRef"
    class="stt"
    :class="{ 'is-in': seen, 'is-open': open }"
    :style="{
      '--stt-paper': paper,
      '--stt-ink': ink,
      '--stt-body-ink': bodyInk,
      '--stt-accent': accent,
      '--stt-grain': String(grain),
    }"
    @pointermove="onRootMove"
    @pointerleave="sim.ptr = null"
  >
    <div class="stt-frame">
      <div class="stt-flapwrap">
        <div ref="flapRef" class="stt-flap">
          <div v-if="meta.length" class="stt-meta">
            <span v-for="(m, idx) in meta.slice(0, 3)" :key="idx">({{ m }})</span>
          </div>

          <div class="stt-head">
            <h1 :id="titleId" class="stt-title">
              <span class="stt-sr">{{ title }}{{ titleAccent }}</span>
              <span aria-hidden="true">
                <span
                  v-for="(ch, i) in Array.from(title)"
                  :key="`t-${i}`"
                  class="stt-ch"
                  :style="{ '--i': i }"
                >{{ ch }}</span>
                <em v-if="titleAccent">
                  <span
                    v-for="(ch, j) in Array.from(titleAccent)"
                    :key="`a-${j}`"
                    class="stt-ch"
                    :style="{ '--i': title.length + j }"
                  >{{ ch }}</span>
                </em>
              </span>
            </h1>

            <p v-if="topic" class="stt-topic-pen">{{ topic }}</p>
          </div>

          <div class="stt-dock">
            <button
              ref="topRef"
              type="button"
              class="stt-btn stt-btn-top"
              aria-label="解开信封绳结查看核心结论"
              :aria-controls="`${uid}note`"
              :aria-expanded="open"
              :tabindex="open ? -1 : 0"
              :aria-hidden="open || undefined"
              @click="toggle(true)"
            >
              <span ref="spinTopRef" class="stt-spin">
                <svg viewBox="-100 -100 200 200" aria-hidden="true" focusable="false">
                  <defs>
                    <filter :id="`${uid}tp`" x="-5%" y="-5%" width="110%" height="110%">
                      <feTurbulence type="fractalNoise" baseFrequency="1.1" numOctaves="3" seed="7" result="n" />
                      <feDiffuseLighting in="n" surfaceScale="1.4" diffuseConstant="1.05" lighting-color="#fff" result="l">
                        <feDistantLight azimuth="235" elevation="56" />
                      </feDiffuseLighting>
                      <feComposite in="l" in2="SourceGraphic" operator="arithmetic" k1="0.62" k2="0" k3="0.44" k4="0" result="m" />
                      <feComposite in="m" in2="SourceAlpha" operator="in" />
                    </filter>
                    <linearGradient :id="`${uid}tm`" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0" stop-color="#d9def5" />
                      <stop offset=".3" stop-color="#6b75a8" />
                      <stop offset=".55" stop-color="#1a1f45" />
                      <stop offset=".8" stop-color="#8d97c8" />
                      <stop offset="1" stop-color="#262b58" />
                    </linearGradient>
                    <linearGradient :id="`${uid}tn`" x1="1" y1="1" x2="0" y2="0">
                      <stop offset="0" stop-color="#c4cbea" />
                      <stop offset=".45" stop-color="#3a4274" />
                      <stop offset="1" stop-color="#11142e" />
                    </linearGradient>
                    <mask :id="`${uid}th`">
                      <rect x="-100" y="-100" width="200" height="200" fill="#fff" />
                      <circle r="12.5" fill="#000" />
                    </mask>
                  </defs>
                  <g :mask="`url(#${uid}th)`">
                    <circle r="95" :fill="accent" :filter="`url(#${uid}tp)`" />
                    <circle r="33" fill="none" stroke="rgba(0,0,0,.16)" stroke-width="3.5" />
                    <circle r="35.5" fill="none" stroke="rgba(255,255,255,.14)" stroke-width="1.5" />
                    <circle r="26" :fill="`url(#${uid}tm)`" />
                    <circle r="26" fill="none" stroke="rgba(0,0,0,.45)" stroke-width="1" />
                    <circle r="18.5" :fill="`url(#${uid}tn)`" />
                    <circle r="13" fill="none" stroke="#0b0d22" stroke-width="2.2" />
                  </g>
                </svg>
              </span>
              <svg class="stt-gloss" viewBox="-100 -100 200 200" aria-hidden="true" focusable="false">
                <defs>
                  <radialGradient :id="`${uid}tg`" cx=".32" cy=".26" r=".85">
                    <stop offset="0" stop-color="#fff" stop-opacity=".26" />
                    <stop offset=".5" stop-color="#fff" stop-opacity="0" />
                    <stop offset="1" stop-color="#000" stop-opacity=".24" />
                  </radialGradient>
                  <mask :id="`${uid}tk`">
                    <rect x="-100" y="-100" width="200" height="200" fill="#fff" />
                    <circle r="12.5" fill="#000" />
                  </mask>
                </defs>
                <g :mask="`url(#${uid}tk)`">
                  <circle r="95" :fill="`url(#${uid}tg)`" />
                  <circle r="94" fill="none" stroke="rgba(255,255,255,.22)" stroke-width="1.4" />
                  <path d="M-17 -12A21 21 0 0 1 -3 -21" fill="none" stroke="rgba(255,255,255,.85)" stroke-width="2.6" stroke-linecap="round" />
                  <path d="M14 15A21 21 0 0 1 3 21" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1.6" stroke-linecap="round" />
                </g>
              </svg>
            </button>
          </div>
          <div class="stt-crease" aria-hidden="true" />
        </div>
      </div>

      <div class="stt-body">
        <div ref="letterRef" :id="`${uid}note`" class="stt-letter" role="region" aria-label="核心共识结案便签">
          <svg class="stt-stamp" viewBox="0 0 150 64" aria-hidden="true" focusable="false">
            <circle cx="32" cy="32" r="26" />
            <circle cx="32" cy="32" r="20.5" />
            <text x="32" y="34.5">{{ meta[1] || '结案' }}</text>
            <path d="M66 18q10-5 20 0t20 0 20 0 20 0M66 28q10-5 20 0t20 0 20 0 20 0M66 38q10-5 20 0t20 0 20 0 20 0M66 48q10-5 20 0t20 0 20 0 20 0" />
          </svg>
          <p v-if="note.kicker" class="stt-note-k">{{ note.kicker }}</p>
          <p v-if="note.text" class="stt-note-t">{{ note.text }}</p>
          <div class="stt-note-row">
            <button type="button" class="stt-cta" @click="handlePrimaryCta">
              <span>{{ note.cta || '阅读行动建议' }}</span>
              <svg viewBox="0 0 12 12" aria-hidden="true">
                <path d="M2.5 9.5L9.5 2.5M4 2.5H9.5V8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
              </svg>
            </button>
            <button type="button" class="stt-ghost" @click="toggle(false)">
              收起信封
            </button>
          </div>
        </div>

        <div class="stt-panel" aria-hidden="true" />
        <div class="stt-dock-b">
          <button
            ref="botRef"
            type="button"
            class="stt-btn"
            :aria-label="open ? '重新系好信封' : '解开信封绳结查看核心结论'"
            :aria-controls="`${uid}note`"
            :aria-expanded="open"
            @click="toggle()"
          >
            <span ref="spinBotRef" class="stt-spin">
              <svg viewBox="-100 -100 200 200" aria-hidden="true" focusable="false">
                <defs>
                  <filter :id="`${uid}bp`" x="-5%" y="-5%" width="110%" height="110%">
                    <feTurbulence type="fractalNoise" baseFrequency="1.1" numOctaves="3" seed="7" result="n" />
                    <feDiffuseLighting in="n" surfaceScale="1.4" diffuseConstant="1.05" lighting-color="#fff" result="l">
                      <feDistantLight azimuth="235" elevation="56" />
                    </feDiffuseLighting>
                    <feComposite in="l" in2="SourceGraphic" operator="arithmetic" k1="0.62" k2="0" k3="0.44" k4="0" result="m" />
                    <feComposite in="m" in2="SourceAlpha" operator="in" />
                  </filter>
                  <linearGradient :id="`${uid}bm`" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0" stop-color="#d9def5" />
                    <stop offset=".3" stop-color="#6b75a8" />
                    <stop offset=".55" stop-color="#1a1f45" />
                    <stop offset=".8" stop-color="#8d97c8" />
                    <stop offset="1" stop-color="#262b58" />
                  </linearGradient>
                  <linearGradient :id="`${uid}bn`" x1="1" y1="1" x2="0" y2="0">
                    <stop offset="0" stop-color="#c4cbea" />
                    <stop offset=".45" stop-color="#3a4274" />
                    <stop offset="1" stop-color="#11142e" />
                  </linearGradient>
                  <mask :id="`${uid}bh`">
                    <rect x="-100" y="-100" width="200" height="200" fill="#fff" />
                    <circle r="12.5" fill="#000" />
                  </mask>
                </defs>
                <g :mask="`url(#${uid}bh)`">
                  <circle r="95" :fill="accent" :filter="`url(#${uid}bp)`" />
                  <circle r="33" fill="none" stroke="rgba(0,0,0,.16)" stroke-width="3.5" />
                  <circle r="35.5" fill="none" stroke="rgba(255,255,255,.14)" stroke-width="1.5" />
                  <circle r="26" :fill="`url(#${uid}bm)`" />
                  <circle r="26" fill="none" stroke="rgba(0,0,0,.45)" stroke-width="1" />
                  <circle r="18.5" :fill="`url(#${uid}bn)`" />
                  <circle r="13" fill="none" stroke="#0b0d22" stroke-width="2.2" />
                </g>
              </svg>
            </span>
            <svg class="stt-gloss" viewBox="-100 -100 200 200" aria-hidden="true" focusable="false">
              <defs>
                <radialGradient :id="`${uid}bg`" cx=".32" cy=".26" r=".85">
                  <stop offset="0" stop-color="#fff" stop-opacity=".26" />
                  <stop offset=".5" stop-color="#fff" stop-opacity="0" />
                  <stop offset="1" stop-color="#000" stop-opacity=".24" />
                </radialGradient>
                <mask :id="`${uid}bk`">
                  <rect x="-100" y="-100" width="200" height="200" fill="#fff" />
                  <circle r="12.5" fill="#000" />
                </mask>
              </defs>
              <g :mask="`url(#${uid}bk)`">
                <circle r="95" :fill="`url(#${uid}bg)`" />
                <circle r="94" fill="none" stroke="rgba(255,255,255,.22)" stroke-width="1.4" />
                <path d="M-17 -12A21 21 0 0 1 -3 -21" fill="none" stroke="rgba(255,255,255,.85)" stroke-width="2.6" stroke-linecap="round" />
                <path d="M14 15A21 21 0 0 1 3 21" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1.6" stroke-linecap="round" />
              </g>
            </svg>
          </button>
        </div>
      </div>
    </div>

    <svg ref="cordRef" class="stt-cord" :class="{ 'is-loose': loose && open }" aria-hidden="true" focusable="false">
      <defs>
        <filter :id="`${uid}s`" x="-10%" y="-10%" width="120%" height="120%">
          <feGaussianBlur stdDeviation="1.6" />
        </filter>
      </defs>
      <path ref="shadowRef" stroke="rgba(0,0,0,.32)" transform="translate(1.2 2.6)" :filter="`url(#${uid}s)`" />
      <path ref="bodyRef" :stroke="cord" />
      <path ref="twistRef" stroke="rgba(255,255,255,.22)" />
      <line ref="tipRef" stroke="#9aa3c7" stroke-linecap="round" />
      <path
        ref="hitRef"
        class="stt-hit"
        @pointerdown="onCordDown"
        @pointermove="onCordMove"
        @pointerup="onCordUp"
        @pointercancel="onCordUp"
      />
    </svg>
  </section>
</template>
