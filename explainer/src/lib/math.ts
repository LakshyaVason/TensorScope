// Pure index and number helpers. Nothing here invents data: every function maps
// between indices or formats a value that came from a captured tensor.

/** Query heads that share one key/value head. Read from the capture, never assumed. */
export function gqaGroup(heads: number, kvHeads: number): number {
  if (kvHeads <= 0 || heads % kvHeads !== 0) throw new Error(`heads ${heads} not divisible by kv heads ${kvHeads}`);
  return heads / kvHeads;
}

export function kvHeadFor(head: number, heads: number, kvHeads: number): number {
  return Math.floor(head / gqaGroup(heads, kvHeads));
}

/** Absolute sequence position of query row i. Prefill: queryLen == keyLen, so abs == i.
 *  Generated-token pass: queryLen 1, keyLen T+1, so row 0 sits at position T. */
export function absoluteQuery(i: number, queryLen: number, keyLen: number): number {
  return keyLen - queryLen + i;
}

/** Causal rule: a query at absolute position p may read keys 0..p. */
export function allowed(j: number, absQuery: number): boolean {
  return j <= absQuery;
}

/** Display bins -> original indices. Every drawn cell keeps the source index it shows. */
export function sampleIndices(n: number, max: number): number[] {
  if (n <= max) return Array.from({ length: n }, (_, k) => k);
  return Array.from({ length: max }, (_, k) => Math.floor((k * n) / max));
}

/** Shortest decimal that reads back as the same float32 — exact, not rounded for looks. */
export function f32(v: number): string {
  if (!Number.isFinite(v)) return v > 0 ? '+∞' : v < 0 ? '−∞' : 'NaN';
  if (v === 0) return Object.is(v, -0) ? '−0' : '0';
  const target = Math.fround(v);
  for (let p = 1; p <= 9; p++) {
    const s = target.toPrecision(p);
    if (Math.fround(parseFloat(s)) === target) return tidy(s);
  }
  return tidy(target.toPrecision(9));
}

function tidy(s: string): string {
  return s.replace('-', '−').replace(/e\+?/, 'e');
}

/** Fixed-width short form for dense tables; f32() is used wherever exactness is claimed. */
export function short(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return f32(v);
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e4 || a < 1e-3)) return tidy(v.toExponential(digits - 1));
  return tidy(v.toFixed(digits));
}

/** Root mean square, computed by TensorScope for display (DERIVED, not a model output). */
export function rms(x: ArrayLike<number>): number {
  let s = 0;
  for (let k = 0; k < x.length; k++) s += x[k] * x[k];
  return Math.sqrt(s / x.length);
}

/** Robust symmetric range for a diverging scale; the legend states the clamp. */
export function absRange(x: ArrayLike<number>, quantile = 0.99): number {
  const vals: number[] = [];
  for (let k = 0; k < x.length; k++) if (Number.isFinite(x[k])) vals.push(Math.abs(x[k]));
  if (!vals.length) return 1;
  vals.sort((a, b) => a - b);
  return vals[Math.min(vals.length - 1, Math.floor(quantile * (vals.length - 1)))] || 1;
}

/** Masked score entries carry the dtype's most negative value added, not a small score. */
export const MASK_THRESHOLD = -1e30;
export function isMaskedScore(v: number): boolean {
  return v < MASK_THRESHOLD;
}
