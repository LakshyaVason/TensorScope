// Layer ruler: fisheye spacing and throw physics, after uberdesigner's "lens ruler".
// Positions are real numbers on 0..max; `max` always comes from the run's layer count.

/** Pixels from the lens to a layer d layers away: wide under the lens, even further out. */
export const mapX = (d: number) => Math.sign(d) * (26 * Math.abs(d) + 20 * (1 - Math.exp(-Math.abs(d) * 1.25)));
/** Number size: the one under the lens is the largest. */
export const mapS = (d: number) => 1 + 0.45 * Math.exp((-d * d) / 0.42);
/** Pointer travel per layer while dragging. */
export const DRAG_PX = 40;

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
export const TAP_TAU = 0.13;
const THROW_TAU = 0.3, MAX_THROW = 40, MAX_OVERSHOOT = 0.4;

/** pos(t) = target + (A + B·t)·e^(−t/τ): starts at the current position and speed, so nothing jumps. */
export type Glide = { t0: number; target: number; A: number; B: number; tau: number };

export function glideTo(t0: number, c: number, v: number, target: number, tau = TAP_TAU): Glide {
  const A = c - target;
  return { t0, target, A, B: v + A / tau, tau };
}

export function glideAt(g: Glide, t: number): { c: number; v: number; done: boolean } {
  const u = Math.max(0, t - g.t0), e = Math.exp(-u / g.tau);
  const off = (g.A + g.B * u) * e, v = (g.B - (g.A + g.B * u) / g.tau) * e;
  const done = Math.abs(off) < 1e-3 && Math.abs(v) < 1e-2;
  return done ? { c: g.target, v: 0, done } : { c: g.target + off, v, done };
}

/** Let go of a drag: coast to the layer the throw would reach, never past either end. */
export function release(t0: number, c: number, speed: number, max: number): Glide {
  let v = clamp(speed, -MAX_THROW, MAX_THROW);
  const tau = TAP_TAU + (THROW_TAU - TAP_TAU) * clamp(Math.abs(v) / 6, 0, 1);
  const aim = Math.round(c + v * tau), target = clamp(aim, 0, max);
  if (aim !== target) {
    const out = aim > target ? 1 : -1;
    const lim = Math.max(0, (MAX_OVERSHOOT * Math.E) / tau - (out * (c - target)) / tau);
    if (out * v > lim) v = out * lim;
  }
  return glideTo(t0, c, v, target, tau);
}

/** Rubber band past either end while dragging: at most 0.6 layer. */
export function band(raw: number, max: number): number {
  if (raw < 0) return (-0.6 * -raw) / (1 - raw);
  if (raw > max) return max + (0.6 * (raw - max)) / (1 + raw - max);
  return raw;
}
/** Inverse of band(), so grabbing a banded ruler doesn't jump. */
export function unband(c: number, max: number): number {
  const inv = (over: number) => { const y = Math.min(over / 0.6, 0.99); return y / (1 - y); };
  return c < 0 ? -inv(-c) : c > max ? max + inv(c - max) : c;
}

/** Layer whose number is nearest to a tap x px from the lens. */
export function tapLayer(x: number, c: number, max: number): number {
  let best = 0, bd = Infinity;
  for (let n = 0; n <= max; n++) {
    const d = Math.abs(mapX(n - c) - x);
    if (d < bd) { bd = d; best = n; }
  }
  return best;
}
