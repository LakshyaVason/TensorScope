import { describe, expect, it } from 'vitest';
import { layout, ORDER } from './layout';

describe('fisheye layout', () => {
  it('keeps computation order left to right in every state', () => {
    for (const f of [null, ...ORDER]) for (const insp of [false, true]) {
      const { rects } = layout(1000, 500, f, insp);
      const xs = ORDER.map((id) => rects[id].x);
      expect(xs.every((x, k) => k === 0 || x > xs[k - 1])).toBe(true);
      Object.values(rects).forEach((r) => {
        expect(r.x).toBeGreaterThanOrEqual(0);
        expect(r.x + r.w).toBeLessThanOrEqual(1000);
        expect(r.y + r.h).toBeLessThanOrEqual(500);
      });
    }
  });
  it('gives the focused node most of the space, inspect even more', () => {
    const f = layout(1000, 500, 'softmax', false).rects.softmax;
    const i = layout(1000, 500, 'softmax', true).rects.softmax;
    expect(f.w).toBeGreaterThan(500);
    expect(i.w).toBeGreaterThan(f.w);
  });
});
