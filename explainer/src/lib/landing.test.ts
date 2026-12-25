import { describe, expect, it } from 'vitest';
import { arcAt, arcControl, GAP, nearest, pickLabels, rowMax, tokenPoints, weightStyle } from './landing';

describe('landing geometry', () => {
  it('spreads tokens end to end with the dip in the middle', () => {
    const p = tokenPoints(3, 100, 300, 50, 10);
    expect(p.map((q) => q.x)).toEqual([100, 200, 300]);
    expect(p[0].y).toBeCloseTo(50);
    expect(p[1].y).toBeCloseTo(60);
    expect(tokenPoints(1, 0, 10, 0, 0)[0].x).toBe(5);
  });
  it('lifts longer arcs higher, capped', () => {
    const a = { x: 0, y: 100 };
    expect(arcControl(a, { x: 40, y: 100 }, 500).y).toBeGreaterThan(arcControl(a, { x: 400, y: 100 }, 500).y);
    expect(arcControl(a, { x: 4000, y: 100 }, 80)).toEqual({ x: 2000, y: 20 });
  });
  it('maps weight to style proportionally; zero and bad input draw nothing', () => {
    expect(weightStyle(0, 1).alpha).toBe(0);
    expect(weightStyle(NaN, 1).alpha).toBe(0);
    expect(weightStyle(1, 0).alpha).toBe(0);
    expect(weightStyle(0.5, 1).alpha).toBeCloseTo(weightStyle(1, 1).alpha / 2);
  });
  it('finds the nearest anchor within the radius', () => {
    const pts = [{ x: 0, y: 0 }, { x: 10, y: 0 }];
    expect(nearest(pts, { x: 7, y: 1 }, 20)).toBe(1);
    expect(nearest(pts, { x: 100, y: 0 }, 20)).toBe(-1);
  });
  it('scales a row by its largest magnitude off the query, ignoring masked entries', () => {
    expect(rowMax(new Float32Array([-3, 9, 2, -3.4e38]), 1)).toBe(3);
    expect(rowMax(new Float32Array([5]), 0)).toBe(0);
  });
  it('hits the arc under the pointer, on either side of the query', () => {
    const pts = [0, 100, 200, 300].map((x) => ({ x, y: 400 }));
    const top = (a: number, b: number) => (400 - GAP + arcControl(pts[a], pts[b], 500).y) / 2;
    expect(arcAt(pts, 3, [0, 1, 2], { x: 150, y: top(3, 0) }, 500, 8)).toBe(0);
    expect(arcAt(pts, 3, [0, 1, 2], { x: 200, y: top(3, 1) }, 500, 8)).toBe(1);
    expect(arcAt(pts, 0, [2], { x: 100, y: top(0, 2) }, 500, 8)).toBe(2);
    expect(arcAt(pts, 3, [0, 1, 2], { x: 150, y: 10 }, 500, 8)).toBe(-1);
  });
  it('keeps labels in priority order without overlaps', () => {
    expect([...pickLabels([10, 11, 14, 10], 5, 18)]).toEqual([10, 14]);
  });
});
