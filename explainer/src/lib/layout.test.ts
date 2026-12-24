import { describe, expect, it } from 'vitest';
import { CAP, layout, ORDER } from './layout';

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
  it('draws overview blocks at content size, never as tall empty boxes', () => {
    for (const [w, h] of [[1000, 560], [1560, 780]]) {
      const { rects } = layout(w, h, null, false);
      for (const id of ['scores', 'softmax', 'heads', 'mlp', 'embed', 'layer_out'] as const) {
        expect(rects[id].h).toBeLessThanOrEqual(CAP[id][1] * Math.min(w / 1000, h / 560) + 1e-9);
        expect(rects[id].h).toBeLessThan(h * 0.45);
      }
    }
  });
  it('scales the overview with the canvas, residual near the bottom; focus uses the full height', () => {
    const small = layout(1000, 560, null, false);
    const big = layout(1540, 860, null, false);
    for (const id of ['scores', 'softmax', 'heads', 'embed'] as const) expect(big.rects[id].h).toBeGreaterThan(small.rects[id].h * 1.3);
    for (const [o, h] of [[small, 560], [big, 860]] as const) {
      expect(o.laneMid[3]).toBeGreaterThan(h * 0.8);
      expect(o.rects.stack.y + o.rects.stack.h).toBeGreaterThan(h - 16);
    }
    expect(layout(1500, 1000, 'heads', false).rects.heads.h).toBeGreaterThan(800);
  });
  it('leaves at least 24px between neighbouring overview blocks so edges are visible lines', () => {
    for (const [w, h] of [[1000, 560], [1540, 860]]) {
      const { rects } = layout(w, h, null, false);
      // the blocks joined by horizontal edges: RMSNorm through Heads
      for (let k = 2; k <= ORDER.indexOf('heads'); k++) {
        const a = rects[ORDER[k - 1]], b = rects[ORDER[k]];
        expect(b.x - (a.x + a.w)).toBeGreaterThanOrEqual(24 - 1e-9);
      }
    }
  });
  it('gives the A·V slot a real box close to Softmax', () => {
    const { rects } = layout(1000, 560, null, false);
    expect(rects.weighted.w).toBeGreaterThan(rects.softmax.w * 0.85);
    expect(rects.weighted.h).toBeCloseTo(rects.softmax.h);
  });
  it('keeps the Q/K/V lane nodes on the same lanes so their edges line up', () => {
    for (const f of [null, 'scores', 'heads'] as const) {
      const { rects } = layout(1000, 480, f, false);
      expect(rects.rope.y).toBeCloseTo(rects.qkv.y);
      expect(rects.rope.h).toBeCloseTo(rects.qkv.h);
    }
  });
});
