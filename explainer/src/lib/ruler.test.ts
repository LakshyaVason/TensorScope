import { describe, expect, it } from 'vitest';
import { band, glideAt, glideTo, mapX, release, tapLayer, unband } from './ruler';

describe('layer ruler', () => {
  for (const max of [0, 23, 35]) {
    it(`a throw always settles on a layer inside 0..${max}`, () => {
      for (const c of [0, max / 2, max, -0.4, max + 0.4]) for (const v of [-500, -7, 0, 0.5, 7, 500]) {
        const g = release(0, c, v, max);
        expect(Number.isInteger(g.target)).toBe(true);
        expect(g.target).toBeGreaterThanOrEqual(0);
        expect(g.target).toBeLessThanOrEqual(max);
        expect(glideAt(g, 60)).toEqual({ c: g.target, v: 0, done: true });
        for (let t = 0; t < 3; t += 0.02) {
          const p = glideAt(g, t).c;
          expect(p).toBeGreaterThan(-1);
          expect(p).toBeLessThan(max + 1);
        }
      }
    });
  }
  it('a glide starts at the current position and speed', () => {
    const p = glideAt(glideTo(5, 3.2, 4, 9), 5);
    expect(p.c).toBeCloseTo(3.2);
    expect(p.v).toBeCloseTo(4);
  });
  it('rubber-bands past the ends and resumes without a jump', () => {
    expect(band(-100, 35)).toBeGreaterThan(-0.6);
    expect(band(200, 35)).toBeLessThan(35.6);
    for (const raw of [-3, -0.2, 0, 12.5, 35, 35.7, 40]) expect(unband(band(raw, 35), 35)).toBeCloseTo(raw);
  });
  it('a tap picks the number under the pointer', () => {
    expect(tapLayer(mapX(3), 10, 35)).toBe(13);
    expect(tapLayer(-9999, 10, 35)).toBe(0);
  });
});
