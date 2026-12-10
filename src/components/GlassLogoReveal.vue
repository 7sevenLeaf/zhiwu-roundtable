<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'

/**
 * WebGL2 Liquid Glass Logo Reveal (ported from zanwei/glass-icon-reveal MIT shader & spring timeline).
 * Plays once on first launch, then emits `complete` so the intro flows seamlessly into the 3-phrase showcase.
 */

const props = withDefaults(defineProps<{
  background?: string
  logoColor?: string
  tileSize?: number
  loop?: boolean
  speed?: number
}>(), {
  background: '#eef3fa',
  logoColor: '#0071e3',
  tileSize: 220,
  loop: false,
  speed: 1.05,
})

const emit = defineEmits<{
  complete: []
}>()

const wrapRef = ref<HTMLDivElement | null>(null)
const fallback = ref(false)
const brandOpacity = ref(0)
const brandBlur = ref(6)
const brandLift = ref(10)

// Bold geometric Zhiwu Roundtable emblem (crisp open arcs + center table + 3 seats, strong SDF refraction)
const ZHIWU_MARK_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240">
  <circle cx="120" cy="120" r="34" fill="#ffffff"/>
  <path fill="none" stroke="#ffffff" stroke-width="20" stroke-linecap="round" d="M56 84 A74 74 0 0 1 184 84"/>
  <path fill="none" stroke="#ffffff" stroke-width="20" stroke-linecap="round" d="M184 156 A74 74 0 0 1 56 156"/>
  <circle cx="120" cy="26" r="16" fill="#ffffff"/>
  <circle cx="38" cy="164" r="16" fill="#ffffff"/>
  <circle cx="202" cy="164" r="16" fill="#ffffff"/>
</svg>`

const TEX = 512
const BOX = 0.74
const TAIL = 1.05
const OUTRO = 0.45

interface Settings {
  tileSize: number
  logoScale: number
  finalScale: number
  logoOffset: [number, number]
  iconPlate: boolean
  keepPlate: boolean
  originalColors: boolean
  opticalDepth: number
  dispersion: number
  colorBleed: number
  doubleBevel: number
  bevelWidth: number
  corner: number
  cornerPull: number
  cornerWidth: number
  cornerFocus: number
  edgeSmear: number
  stretch: number
  tilt: number
  bulge: number
  specular: number
  halo: number
  shadow: number
  ripple: number
  bounce: number
  response: number
  startSize: number
  startZoom: number
  glide: number
  present: number
  drift: number
  swell: number
  focus: number
  sheen: number
  lightTurn: number
  hold: number
  background: string
  plateColor: string
  logoColor: string
}

interface LogoData {
  canvas: HTMLCanvasElement
  sdf: Float32Array
}

function svgToUrl(text: string) {
  const svg = new DOMParser().parseFromString(text, 'image/svg+xml').documentElement
  svg.setAttribute('width', String(TEX))
  svg.setAttribute('height', String(TEX))
  const out = new XMLSerializer().serializeToString(svg).replace(/currentColor/g, '#ffffff')
  return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(out)
}

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('GlassLogoReveal: failed to load SVG'))
    img.src = src
  })
}

function edt1d(grid: Float64Array, offset: number, stride: number, f: Float64Array, v: Uint16Array, z: Float64Array, INF: number) {
  v[0] = 0
  z[0] = -INF
  z[1] = INF
  f[0] = grid[offset]
  for (let q = 1, k = 0, s = 0; q < TEX; q++) {
    f[q] = grid[offset + q * stride]
    const q2 = q * q
    do {
      const r = v[k]
      s = (f[q] - f[r] + q2 - r * r) / (q - r) / 2
    } while (s <= z[k] && --k > -1)
    k++
    v[k] = q
    z[k] = s
    z[k + 1] = INF
  }
  for (let q = 0, k = 0; q < TEX; q++) {
    while (z[k + 1] < q) k++
    const r = v[k]
    const qr = q - r
    grid[offset + q * stride] = f[r] + qr * qr
  }
}

function buildSdf(canvas: HTMLCanvasElement) {
  const n = TEX * TEX
  const alpha = canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, TEX, TEX).data
  const INF = 1e20
  const outer = new Float64Array(n)
  const inner = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const a = alpha[i * 4 + 3] / 255
    if (a >= 1) { outer[i] = 0; inner[i] = INF }
    else if (a <= 0) { outer[i] = INF; inner[i] = 0 }
    else {
      const dd = 0.5 - a
      outer[i] = dd > 0 ? dd * dd : 0
      inner[i] = dd < 0 ? dd * dd : 0
    }
  }
  const f = new Float64Array(TEX)
  const z = new Float64Array(TEX + 1)
  const v = new Uint16Array(TEX)
  for (let x = 0; x < TEX; x++) edt1d(outer, x, TEX, f, v, z, INF)
  for (let y = 0; y < TEX; y++) edt1d(outer, y * TEX, 1, f, v, z, INF)
  for (let x = 0; x < TEX; x++) edt1d(inner, x, TEX, f, v, z, INF)
  for (let y = 0; y < TEX; y++) edt1d(inner, y * TEX, 1, f, v, z, INF)
  const sdf = new Float32Array(n)
  for (let i = 0; i < n; i++) sdf[i] = (Math.sqrt(outer[i]) - Math.sqrt(inner[i])) / TEX
  return sdf
}

let cachedLogoJob: Promise<LogoData> | null = null
function loadMarkData() {
  if (!cachedLogoJob) {
    cachedLogoJob = loadImage(svgToUrl(ZHIWU_MARK_SVG)).then((img) => {
      const out = document.createElement('canvas')
      out.width = out.height = TEX
      const ctx = out.getContext('2d', { willReadFrequently: true })!
      const pad = (TEX * (1 - BOX)) / 2
      ctx.drawImage(img, pad, pad, TEX * BOX, TEX * BOX)
      return { canvas: out, sdf: buildSdf(out) }
    })
  }
  return cachedLogoJob
}

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`

const FRAG = `#version 300 es
precision highp float;
out vec4 outColor;

uniform vec2 uCenter;
uniform float uTile;
uniform sampler2D uSdf;
uniform sampler2D uCol;
uniform float uTexSize;
uniform float uBoxFrac;

uniform float uPlateScale;
uniform float uShapeN;
uniform float uCornerN;
uniform float uOptics;
uniform float uPlateAlpha;
uniform float uLogoHalf;
uniform vec2 uLogoOff;
uniform float uBold;
uniform float uBlur;
uniform float uFrost;
uniform float uDome;
uniform float uDrop;
uniform float uPinch;
uniform float uTilt;
uniform float uRim;
uniform float uHalo;
uniform float uShadow;
uniform float uGhost;
uniform float uRipR;
uniform float uRipA;
uniform float uBare;
uniform float uReach;
uniform float uCornerPull;
uniform float uStreak;
uniform float uWiden;
uniform float uSlab;
uniform float uEtaSpread;
uniform float uFocus;
uniform float uFocusK;
uniform float uFocusSplit;
uniform float uRimLine;
uniform float uCornerOn;
uniform float uDissolve;
uniform float uGlow;
uniform float uFaceDisp;
uniform float uVivid;

uniform float uDisp;
uniform float uDouble;
uniform float uBevelW;
uniform float uSpec;
uniform float uIconPlate;
uniform float uUseColor;
uniform float uLightScene;
uniform float uLightGlass;
uniform float uKeep;
uniform float uSheen;
uniform float uSweep;
uniform float uLightAng;

uniform vec3 uBg;
uniform vec3 uPlateCol;
uniform vec3 uLogoCol;

float px;

vec2 rot(vec2 v, float a) { float c = cos(a), s = sin(a); return vec2(c * v.x - s * v.y, s * v.x + c * v.y); }

vec4 logoAt(vec2 q, float blur, float aa) {
  float L = uLogoHalf;
  float k = 0.5 * uBoxFrac / L;
  vec2 uv = vec2(0.5 + (q.x - uLogoOff.x) * k, 0.5 - (q.y - uLogoOff.y) * k);
  float d = texture(uSdf, uv).r / k;
  float w = 0.75 * aa + blur;
  float a = 1.0 - smoothstep(-w, w, d - uBold * L);
  return vec4(uLogoCol, a);
}

float shape(vec2 p, float scale, float n, out vec2 nOut, out float g, out vec2 dg) {
  vec2 pp = p / scale;
  vec2 a = max(abs(pp), vec2(1e-6));
  g = pow(pow(a.x, n) + pow(a.y, n), 1.0 / n);
  dg = sign(pp) * pow(a, vec2(n - 1.0)) * pow(max(g, 1e-6), 1.0 - n);
  float dgl = max(length(dg), 1e-6);
  nOut = dg / dgl;
  return (g - 1.0) / dgl * scale;
}

float contourRadius(vec2 p, float scale, float n) {
  vec2 a = max(abs(p / scale), vec2(1e-4));
  vec2 a1 = pow(a, vec2(n - 1.0));
  vec2 a2 = pow(a, vec2(n - 2.0));
  float k = (n - 1.0) * (a2.x * a1.y * a1.y + a2.y * a1.x * a1.x) / pow(max(dot(a1, a1), 1e-30), 1.5);
  return scale / max(k, 1e-3);
}

vec2 refractSample(float x, float bwF, float eta, float R, vec2 dirOut, vec2 p, float dome, float offMul) {
  float u = clamp(1.0 - x, 0.0, 0.995);
  float th = asin(u), thr = asin(u / eta);
  float z = uSlab + bwF * sqrt(1.0 - u * u);
  float off = offMul * z * tan(th - thr);
  off = off / (1.0 + off / (6.0 * R));
  return p - (dirOut * off + p * dome) * uOptics;
}

float gauss(float x, float c, float w) { float d = (x - c) / w; return exp(-0.5 * d * d); }
float band(float x, float a, float b, float w) { return smoothstep(a - w, a, x) * (1.0 - smoothstep(b, b + w, x)); }
float bump(float x, float c, float w) { float d = (x - c) / w; return exp(-0.5 * d * d); }
vec3 spectrum(float x) {
  return vec3(bump(x, 0.34, 0.2) + 0.08 * bump(x, 0.93, 0.05), bump(x, 0.58, 0.1), bump(x, 0.8, 0.11));
}
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main() {
  px = 2.0 / uTile;
  vec2 p = (gl_FragCoord.xy - uCenter) * px;

  vec4 lg = logoAt(p, uBlur, px);
  vec3 plain = mix(uBg, lg.rgb, lg.a * uBare);

  vec2 nOut, dg; float g;
  float sd = shape(p, uPlateScale, uShapeN, nOut, g, dg);
  float s = -sd;
  float bw = max(uBevelW, 0.004) * uPlateScale;
  float x = clamp(s / bw, 0.0, 1.0);
  float R = contourRadius(p, uPlateScale, uShapeN);
  vec2 pq = p * p;
  float diag = 4.0 * pq.x * pq.y / max((pq.x + pq.y) * (pq.x + pq.y), 1e-6);
  float tilt = mix(1.0 - uTilt, 1.0, smoothstep(-0.02, 0.02, p.x * p.y));
  float pinchPart = uPinch * min(g * g, 1.0) * diag * diag * tilt;
  float dome = uDome * (1.0 - min(g * g, 1.0)) + pinchPart;
  vec2 dirOut = normalize(mix(nOut, p / max(length(p), 1e-4), 0.2));
  float cornerness = max(smoothstep(0.1, 0.9, 4.0 * nOut.x * nOut.x * nOut.y * nOut.y), smoothstep(0.15, 0.75, diag));
  float offMul = 1.0 + 0.4 * max(uCornerPull - 1.0, 0.0) * tilt * cornerness * uCornerOn;
  vec2 focus = sign(p) * (pow(0.5, 1.0 / uShapeN) - uFocus * 0.70710678) * uPlateScale;
  float focusW = tilt * cornerness * uOptics * uCornerOn;
  float bwF = max(uReach, 0.004) * (1.0 + uWiden * tilt * cornerness * uCornerOn);
  float xf = clamp(s / bwF, 0.0, 1.0);
  vec2 qc = refractSample(xf, bwF, 1.5, R, dirOut, p, dome, offMul);
  float foot = max(max(length(dFdx(qc)), length(dFdy(qc))), 0.25 * px);

  vec3 bg = uBg;
  vec3 lift = mix(uBg + vec3(0.06), mix(uBg, vec3(1.0), 0.55), uLightScene);
  if (uGhost > 0.001) {
    vec2 gn, gdg; float gg;
    float gsd = shape(p, 1.0, uCornerN, gn, gg, gdg);
    bg = mix(bg, lift, uGhost * 0.12 * (1.0 - smoothstep(-0.16, 0.14, gsd)));
    bg *= 1.0 - uGhost * 0.03 * uLightScene * exp(-max(gsd, 0.0) / 0.12) * step(0.0, gsd);
  }
  float outside = max(sd, 0.0);
  if (uRipA > 0.001) {
    float d0 = (uRipR - 1.0) * uPlateScale;
    float rx = (sd - d0) / 0.022;
    float ring = exp(-rx * rx);
    bg += uRipA * ring * (0.04 * (0.55 + 0.45 * dot(nOut, normalize(vec2(-0.5, 0.8))))) * mix(0.5, 1.0, uLightScene);
    bg -= uRipA * 0.016 * uLightScene * exp(-(rx - 1.6) * (rx - 1.6));
  }
  float shadowFall = max(sd, 0.0) / (0.9 * uPlateScale);
  bg *= 1.0 - uShadow * 0.03 * exp(-shadowFall * shadowFall) * step(0.0, sd);
  vec3 haloCol = mix(vec3(0.62, 0.69, 0.80), vec3(1.0), uLightScene);
  bg = mix(bg, haloCol, clamp(uHalo * (0.30 * exp(-outside / (0.025 * uPlateScale)) + 0.07 * exp(-outside / (0.12 * uPlateScale))), 0.0, 1.0) * step(0.0, sd));

  vec3 col = bg;
  float soft = px + uBlur * 0.8 + 0.06 * uDissolve * (1.0 - uKeep) * uPlateScale;
  if (sd < soft) {
    vec3 back = mix(uBg, uPlateCol, uIconPlate);
    vec3 liftG = mix(back + vec3(0.06), mix(back, vec3(1.0), 0.55), uLightGlass);
    float rblur = uBlur + 0.05 * length(qc - p) + min(uGlow * uOptics * (1.0 - xf) * foot / px, 0.04);

    float cornerW = smoothstep(0.1, 0.9, 4.0 * nOut.x * nOut.x * nOut.y * nOut.y);
    float streak = 0.35 * uStreak * bw * mix(0.15, 1.0, cornerW) * pow(1.0 - xf, 1.5) * uOptics;
    vec2 tangent = vec2(-nOut.y, nOut.x);
    vec3 acc = vec3(0.0), wsum = vec3(0.0);
    for (int i = 0; i < 16; i++) {
      float lam = (float(i) + 0.5) / 16.0;
      float c = uDisp * (1.0 - 2.0 * lam);
      vec2 along = tangent * (streak * 2.0 * (fract(float(i) * 0.618034 + 0.31) - 0.5));
      float cf = uDisp * (1.0 - 2.0 * lam) * (lam > 0.5 ? 1.0 : 0.5);
      vec2 sp = refractSample(xf, bwF, 1.5 + uEtaSpread * c, R, dirOut, p + along, dome + pinchPart * 0.3 * c, offMul);
      vec2 focusL = focus - sign(p) * (0.70710678 * uFocusSplit * c * uPlateScale);
      float wFocus = pow(1.0 - xf, uFocusK) * smoothstep(0.0, uRimLine * (1.0 + 0.6 * c), xf);
      sp = mix(sp, mix(p + along, focusL, wFocus), focusW);
      float faceOnly = smoothstep(0.7, 1.0, xf) * uOptics;
      sp *= 1.0 + uFaceDisp * cf * faceOnly;
      vec4 l = logoAt(sp, rblur + 0.12 * streak + uFaceDisp * 0.5 * max(c, 0.0) * faceOnly, foot);
      vec3 w = spectrum(lam);
      acc += mix(back, l.rgb, l.a) * w;
      wsum += w;
    }
    vec3 trans = acc / wsum;
    float tl = dot(trans, vec3(0.2126, 0.7152, 0.0722));
    trans = clamp(tl + (trans - tl) * (1.0 + uVivid * uOptics), 0.0, 1.0);
    float hazeLum = dot(trans, vec3(0.2126, 0.7152, 0.0722));
    float hazeGate = mix(1.0 - smoothstep(0.25, 0.75, hazeLum), smoothstep(0.25, 0.75, hazeLum), uLightGlass);
    trans = mix(trans, liftG, uFrost * 0.45 * hazeGate);

    float glassAmt = pow(1.0 - uDissolve, 1.5);
    float lit = uSpec * glassAmt;

    float sc = uPlateScale;
    float tLum = dot(trans, vec3(0.2126, 0.7152, 0.0722));
    float lightOnly = smoothstep(0.35, 0.85, tLum);
    float hw = smoothstep(-0.85, 0.5, dot(nOut, rot(vec2(0.5, 0.866), uLightAng)));
    float tileBand = band(s, 0.016 * sc, 0.075 * sc, 0.022 * sc);
    float dropBand = (1.0 - smoothstep(0.06 * sc, 0.13 * sc, s)) * smoothstep(0.0, 0.004 * sc, s);
    float glow = mix(0.32 * tileBand, 0.75 * dropBand, uDrop) * lightOnly;
    float edgeLine = gauss(s, 0.005 * sc, 0.0045 * sc);
    float lip = gauss(s, 0.15 * sc, 0.007 * sc) * uDouble * (1.0 - uDrop);
    vec3 glass = mix(trans, vec3(1.0), glow * glassAmt);
    glass += (0.075 * hw * edgeLine + 0.06 * (0.4 + 0.6 * hw) * lip) * lit;
    glass *= 1.0 - 0.05 * (1.0 - hw) * edgeLine * glassAmt * (1.0 - uDrop);
    glass = mix(glass, vec3(1.0), 0.55 * uDrop * glassAmt * edgeLine);

    float sweepD = dot(p / uPlateScale, normalize(vec2(0.8, 0.6))) - uSweep;
    float sheen = uSheen * glassAmt * exp(-sweepD * sweepD / 0.03) * (0.55 + 0.45 * (1.0 - x));
    glass = mix(glass, vec3(1.0), sheen * 0.42);

    float cov = clamp(0.5 - sd / soft, 0.0, 1.0);
    col = mix(bg, glass, cov);
  }

  vec3 outc = mix(plain, col, uPlateAlpha);
  outc += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  outColor = vec4(outc, 1.0);
}`

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x)
const mix = (a: number, b: number, t: number) => a + (b - a) * t
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a))
  return t * t * (3 - 2 * t)
}
const smoother = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a))
  return t * t * t * (t * (t * 6 - 15) + 10)
}

function hexToRgb(hex: string): [number, number, number] {
  let h = hex.replace('#', '')
  if (h.length === 3) h = h.replace(/./g, '$&$&')
  const v = parseInt(h.slice(0, 6), 16) || 0
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255]
}

function spring(t: number, response: number, damping: number) {
  if (t <= 0) return 0
  const w = (2 * Math.PI) / response
  if (damping >= 1) return 1 - Math.exp(-w * t) * (1 + w * t)
  const wd = w * Math.sqrt(1 - damping * damping)
  return 1 - Math.exp(-damping * w * t) * (Math.cos(wd * t) + ((damping * w) / wd) * Math.sin(wd * t))
}

function timeToReach(level: number, response: number, damping: number) {
  let lo = 0
  let hi = 3
  for (let i = 0; i < 36; i++) {
    const mid = (lo + hi) / 2
    if (spring(mid, response, damping) < level) lo = mid
    else hi = mid
  }
  return hi
}

function frameAt(T: number, P: Settings, outro = 0) {
  const tx = P.present
  const keep = P.keepPlate ? 1 : 0
  const damping = 1 - P.bounce
  const grow = spring(T + 0.01, P.response, damping)
  const tl = timeToReach(0.85, P.response, damping) - 0.01
  const tm = timeToReach(0.92, P.response, damping) - 0.01
  const morph = spring(T - tm, 0.4, 1)
  const drop = 1 - smooth(0.05, 1, morph)
  const appear = smooth(0, 0.08, T)
  const drift = P.drift * spring(T - 0.3, 2.2, 1)
  const zoomIn = 0.25 * spring(T, 0.7, 1) + 0.75 * smoother(0, P.glide, T)
  const settle = spring(T - 0.5, 2.4, 1)
  const exit = spring(T - tx, 0.95, 1)
  const release = spring(T - tx - 0.05, 0.65, 1)
  const dome = 0.15 * P.bulge * (1 - smooth(0.4, 0.95, grow))
  const view = (1 + (P.startZoom - 1) * (1 - zoomIn)) * (1 - 0.045 * settle) * mix(1, P.finalScale, exit) * (1 - 0.06 * outro)
  const bandW = mix(P.bevelWidth, Math.max(P.bevelWidth, 0.4), drop)
  const plateScale = mix(P.startSize, 1, grow) * (1 + drift) * (1 + 0.14 * release * (1 - keep))
  return {
    uPlateScale: plateScale,
    uShapeN: mix(2, P.corner, morph),
    uCornerN: P.corner,
    uOptics: 1 - smooth(0.55, 1, release),
    uPlateAlpha: appear * (1 - smooth(0.45, 1, release)),
    uLogoHalf: P.logoScale * view,
    uLogoOff: [P.logoOffset[0] * view, P.logoOffset[1] * view] as [number, number],
    uKeep: keep,
    uSheen: P.sheen,
    uSweep: mix(-1.6, 1.6, smoother(0.85, tx - 0.1, T)),
    uLightAng: P.lightTurn * smoother(0.35, tx + 0.4, T),
    uBold: P.swell * 0.03 * (1 - zoomIn),
    uBlur: P.focus * 0.05 * (1 - smooth(0.3, 0.95, grow)) + 0.03 * outro,
    uFrost: P.focus * (1 - smooth(0.5, 0.95, grow)),
    uPinch: 0.38 * P.stretch * smooth(0.1, 0.9, morph) * smooth(0.75, 0.97, zoomIn),
    uTilt: P.tilt,
    uDome: dome,
    uDrop: drop,
    uRim: 1 + 0.8 * drop,
    uHalo: P.halo * (0.5 + 0.5 * drop),
    uShadow: P.shadow * smooth(0.45, 0.8, grow) * (1 - smooth(0, 0.6, morph)),
    uGhost: smooth(0, 0.03, T) * (1 - smooth(0.04, 0.08, T)),
    uRipR: 1 + 0.9 * Math.max(0, T - tl),
    uRipA: P.ripple * smooth(tl, tl + 0.06, T) * Math.exp(-Math.max(0, T - tl) / 0.6),
    uBare: smooth(tx - 0.25, tx, T) * (1 - outro),
    uReach: bandW * plateScale,
    uCornerPull: P.cornerPull,
    uStreak: P.edgeSmear,
    uWiden: P.cornerWidth,
    uSlab: 0.3 * P.opticalDepth,
    uEtaSpread: 0.06,
    uFocus: P.cornerFocus,
    uFocusK: 1.0,
    uFocusSplit: 0.056 * P.colorBleed,
    uRimLine: 0.09,
    uCornerOn: smooth(0.35, 1, morph),
    uGlow: 0.012 * P.colorBleed,
    uFaceDisp: 0.012 * P.dispersion,
    uVivid: 0.85,
    uDissolve: release,
    uDisp: P.dispersion,
    uDouble: P.doubleBevel,
    uBevelW: bandW * (1 - release),
    uSpec: P.specular,
    uIconPlate: 0,
    uUseColor: 0,
    uLightScene: 1,
    uLightGlass: 1,
    uBg: hexToRgb(P.background),
    uPlateCol: hexToRgb(P.plateColor),
    uLogoCol: hexToRgb(P.logoColor),
  }
}

let disposeFn: (() => void) | null = null
let fallbackTimer = 0

onMounted(() => {
  const wrap = wrapRef.value
  if (!wrap) return

  const settings: Settings = {
    tileSize: props.tileSize,
    logoScale: 0.54,
    finalScale: 0.86,
    logoOffset: [0, 0],
    iconPlate: false,
    keepPlate: false,
    originalColors: false,
    opticalDepth: 1.1,
    dispersion: 1.75,
    colorBleed: 1.25,
    doubleBevel: 1,
    bevelWidth: 0.14,
    corner: 4.8,
    cornerPull: 2.1,
    cornerWidth: 2.2,
    cornerFocus: 0.58,
    edgeSmear: 2.85,
    stretch: 0,
    tilt: 0.35,
    bulge: 1,
    specular: 1,
    halo: 0,
    shadow: 1,
    ripple: 1,
    bounce: 0,
    response: 0.42,
    startSize: 0.28,
    startZoom: 1.38,
    glide: 1.45,
    present: 1.8,
    drift: 0.12,
    swell: 0.5,
    focus: 1,
    sheen: 1,
    lightTurn: 0.9,
    hold: 0.55,
    background: props.background,
    plateColor: '#ffffff',
    logoColor: props.logoColor,
  }

  const canvas = document.createElement('canvas')
  canvas.setAttribute('aria-hidden', 'true')
  canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;z-index:0'
  wrap.prepend(canvas)

  const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false })
  if (!gl) {
    canvas.remove()
    fallback.value = true
    fallbackTimer = window.setTimeout(() => emit('complete'), 1600)
    return
  }

  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type)!
    gl.shaderSource(sh, src)
    gl.compileShader(sh)
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || 'shader')
    return sh
  }

  let prog: WebGLProgram
  try {
    prog = gl.createProgram()!
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT))
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG))
    gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('program')
  } catch {
    canvas.remove()
    fallback.value = true
    fallbackTimer = window.setTimeout(() => emit('complete'), 1500)
    return
  }

  gl.useProgram(prog)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  const loc = gl.getAttribLocation(prog, 'aPos')
  gl.enableVertexAttribArray(loc)
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0)

  const U: Record<string, WebGLUniformLocation | null> = {}
  const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) as number
  for (let i = 0; i < count; i++) {
    const info = gl.getActiveUniform(prog, i)!
    U[info.name] = gl.getUniformLocation(prog, info.name)
  }

  const sdfTex = gl.createTexture()
  const colTex = gl.createTexture()
  gl.uniform1i(U.uSdf, 0)
  gl.uniform1i(U.uCol, 1)

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  let ready = false
  let t = reduceMotion ? settings.present : 0
  let holdLeft = 0
  let finished = false
  let raf = 0
  let last = performance.now()
  const end = settings.present + TAIL

  function renderFrame(outroVal: number) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const cw = canvas.clientWidth || window.innerWidth
    const ch = canvas.clientHeight || window.innerHeight
    const w = Math.max(1, Math.round(cw * dpr))
    const h = Math.max(1, Math.round(ch * dpr))
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }
    const tile = Math.min(settings.tileSize, Math.min(cw, ch) / 1.7)
    const fr = frameAt(Math.min(t, end), settings, outroVal)
    gl!.viewport(0, 0, w, h)
    gl!.uniform2f(U.uCenter, w / 2, h / 2)
    gl!.uniform1f(U.uTile, tile * dpr)
    gl!.uniform1f(U.uTexSize, TEX)
    gl!.uniform1f(U.uBoxFrac, BOX)
    for (const k in fr) {
      const v = fr[k as keyof typeof fr]
      if (typeof v === 'number' && U[k]) gl!.uniform1f(U[k], v)
    }
    gl!.uniform3fv(U.uBg, fr.uBg)
    gl!.uniform3fv(U.uPlateCol, fr.uPlateCol)
    gl!.uniform3fv(U.uLogoCol, fr.uLogoCol)
    gl!.uniform2fv(U.uLogoOff, fr.uLogoOff)
    gl!.drawArrays(gl!.TRIANGLES, 0, 3)
  }

  function tick(now: number) {
    raf = 0
    if (!ready || finished) return
    const dt = Math.min(0.08, (now - last) / 1000)
    last = now

    if (holdLeft > 0) {
      holdLeft -= dt
      const outroVal = clamp01(1 - holdLeft / OUTRO)
      brandOpacity.value = 1 - outroVal
      brandBlur.value = outroVal * 5
      brandLift.value = -outroVal * 4
      renderFrame(outroVal)
      if (holdLeft <= 0) {
        if (props.loop) {
          t = 0
          holdLeft = 0
          brandOpacity.value = 0
        } else {
          finished = true
          emit('complete')
          return
        }
      }
    } else {
      t += dt * props.speed
      // Fade in right as the glass cover retracts (t from present to present + 0.55)
      const revealP = smooth(settings.present - 0.05, settings.present + 0.55, t)
      brandOpacity.value = revealP
      brandBlur.value = (1 - revealP) * 6
      brandLift.value = (1 - revealP) * 10
      if (t >= end) {
        t = end
        holdLeft = settings.hold + OUTRO
      }
      renderFrame(0)
    }
    raf = requestAnimationFrame(tick)
  }

  let cancelled = false
  loadMarkData().then((data) => {
    if (cancelled) return
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, sdfTex)
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, TEX, TEX, 0, gl.RED, gl.FLOAT, data.sdf)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, colTex)
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, data.canvas)
    gl.generateMipmap(gl.TEXTURE_2D)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

    ready = true
    last = performance.now()
    raf = requestAnimationFrame(tick)
  }).catch(() => {
    fallback.value = true
    fallbackTimer = window.setTimeout(() => emit('complete'), 1400)
  })

  disposeFn = () => {
    cancelled = true
    if (raf) cancelAnimationFrame(raf)
    gl.getExtension('WEBGL_lose_context')?.loseContext()
    canvas.remove()
  }
})

onUnmounted(() => {
  window.clearTimeout(fallbackTimer)
  disposeFn?.()
})
</script>

<template>
  <div
    ref="wrapRef"
    class="glass-logo-reveal"
    role="img"
    aria-label="智晤圆桌标志揭示动画"
    :style="{ backgroundColor: background }"
    @click="emit('complete')"
  >
    <div v-if="fallback" class="glass-logo-fallback">
      <svg viewBox="0 0 240 240" width="96" height="96" aria-hidden="true">
        <circle cx="120" cy="120" r="44" :fill="logoColor" />
        <path :fill="logoColor" d="M120 20c28 0 53 11 71 29a14 14 0 0 1-20 20 72 72 0 0 0-102 0 14 14 0 0 1-20-20c18-18 43-29 71-29Z" />
        <path :fill="logoColor" d="M120 220c-28 0-53-11-71-29a14 14 0 0 1 20-20 72 72 0 0 0 102 0 14 14 0 0 1 20 20c-18 18-43 29-71 29Z" />
        <circle cx="34" cy="120" r="16" :fill="logoColor" />
        <circle cx="206" cy="120" r="16" :fill="logoColor" />
      </svg>
    </div>
    <span
      class="glass-logo-brand"
      :style="{
        opacity: brandOpacity,
        transform: `translate(-50%, ${brandLift}px)`,
        filter: `blur(${brandBlur}px)`,
      }"
    >
      智晤圆桌
    </span>
  </div>
</template>
