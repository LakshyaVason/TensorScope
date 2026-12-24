import { describe, expect, it } from 'vitest';
import { arcControl, nearest, tokenPoints, weightStyle } from './landing';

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
});
