// Arc geometry and drawing shared by the arrival screen and the stage. Display only:
// values are passed through, never computed.
import { isMaskedScore } from './math';

export type Pt = { x: number; y: number };

/** n token anchors spread over [x0, x1], on a gentle arc that dips by `sag` in the middle. */
export function tokenPoints(n: number, x0: number, x1: number, y: number, sag: number): Pt[] {
  return Array.from({ length: n }, (_, i) => {
    const t = n > 1 ? i / (n - 1) : 0.5;
    return { x: x0 + (x1 - x0) * t, y: y + sag * Math.sin(Math.PI * t) };
  });
}

/** Control point of the quadratic arc from a to b: above the midpoint, higher for longer spans. */
export function arcControl(a: Pt, b: Pt, maxLift: number): Pt {
  const lift = Math.min(maxLift, 24 + Math.abs(b.x - a.x) * 0.55);
  return { x: (a.x + b.x) / 2, y: Math.min(a.y, b.y) - lift };
}

/** Opacity and stroke width proportional to a captured weight relative to the row's largest.
 *  A zero weight (masked key) draws nothing. */
export function weightStyle(w: number, max: number): { alpha: number; width: number } {
  const t = max > 0 && Number.isFinite(w) ? Math.max(0, Math.min(1, w / max)) : 0;
  return t === 0 ? { alpha: 0, width: 0 } : { alpha: 0.9 * t, width: 0.5 + 3.5 * t };
}

/** Index of the anchor nearest p within `radius`, or -1. */
export function nearest(pts: Pt[], p: Pt, radius: number): number {
  let best = -1, bd = radius * radius;
  pts.forEach((q, i) => {
    const d = (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
    if (d <= bd) { bd = d; best = i; }
  });
  return best;
}

/** Arcs meet the tokens this far above their dots. */
export const GAP = 10;

/** Largest magnitude in the row on a token other than the query. Masked entries don't count. */
export function rowMax(row: Float32Array, q: number): number {
  let max = 0;
  row.forEach((v, j) => { if (j !== q && Number.isFinite(v) && !isMaskedScore(v) && Math.abs(v) > max) max = Math.abs(v); });
  return max;
}

/** One captured row as arcs from the query to every other token; `only` draws a single key. */
export function strokeRow(ctx: CanvasRenderingContext2D, pts: Pt[], q: number, row: Float32Array, color: (v: number) => string,
                          mul: number, lift: number, max = rowMax(row, q), only: number | null = null) {
  if (mul <= 0 || !pts[q]) return;
  for (let j = 0; j < pts.length && j < row.length; j++) {
    if (j === q || (only != null && j !== only) || isMaskedScore(row[j])) continue;
    const st = weightStyle(Math.abs(row[j]), max);
    if (st.alpha * mul < 0.004) continue; // under one 8-bit step: invisible
    const a = pts[q], b = pts[j], c = arcControl(a, b, lift);
    ctx.strokeStyle = color(row[j]);
    ctx.globalAlpha = st.alpha * mul;
    ctx.lineWidth = st.width;
    ctx.beginPath(); ctx.moveTo(a.x, a.y - GAP); ctx.quadraticCurveTo(c.x, c.y, b.x, b.y - GAP); ctx.stroke();
  }
}

/** Key whose arc passes nearest p (within `radius` px vertically), or -1. The control point sits
 *  midway in x, so x is linear in the curve parameter and the arc's height at p.x is exact. */
export function arcAt(pts: Pt[], q: number, keys: number[], p: Pt, lift: number, radius: number): number {
  let best = -1, bd = radius;
  const a = pts[q];
  for (const j of keys) {
    const b = pts[j];
    if (!a || !b || a.x === b.x) continue;
    const t = (p.x - a.x) / (b.x - a.x);
    if (t < 0 || t > 1) continue;
    const y = (1 - t) ** 2 * (a.y - GAP) + 2 * t * (1 - t) * arcControl(a, b, lift).y + t * t * (b.y - GAP);
    const d = Math.abs(y - p.y);
    if (d <= bd) { bd = d; best = j; }
  }
  return best;
}

/** Columns that keep a label when there is no room for all: earlier entries win, neighbours
 *  closer than `gap` px to one already kept are dropped. */
export function pickLabels(order: number[], colW: number, gap: number): Set<number> {
  const kept: number[] = [];
  for (const i of order) if (kept.every((k) => Math.abs(k - i) * colW >= gap)) kept.push(i);
  return new Set(kept);
}
