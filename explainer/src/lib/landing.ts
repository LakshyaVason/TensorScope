// Pure geometry for the arrival screen. Display only: weights are passed through, never computed.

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
