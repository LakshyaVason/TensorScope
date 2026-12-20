import { describe, expect, it } from 'vitest';
import { absoluteQuery, allowed, f32, gqaGroup, isMaskedScore, kvHeadFor, sampleIndices } from './math';

describe('grouped-query mapping', () => {
  it('derives the group from the counts', () => {
    expect(gqaGroup(32, 8)).toBe(4);
    expect(gqaGroup(14, 2)).toBe(7); // Qwen2.5-0.5B
    expect(gqaGroup(16, 16)).toBe(1); // plain MHA
  });
  it('maps every query head to the kv head that serves it', () => {
    expect([0, 3, 4, 31].map((h) => kvHeadFor(h, 32, 8))).toEqual([0, 0, 1, 7]);
    expect([0, 6, 7, 13].map((h) => kvHeadFor(h, 14, 2))).toEqual([0, 0, 1, 1]);
  });
  it('refuses counts that cannot be grouped', () => {
    expect(() => gqaGroup(10, 4)).toThrow();
  });
});

describe('causal eligibility uses absolute positions', () => {
  it('prefill rows sit at their own index', () => {
    expect(absoluteQuery(5, 15, 15)).toBe(5);
    expect(allowed(5, 5)).toBe(true);
    expect(allowed(6, 5)).toBe(false);
  });
  it('the generated-token row (query len 1, key len T+1) may read every key', () => {
    const abs = absoluteQuery(0, 1, 16);
    expect(abs).toBe(15);
    expect(Array.from({ length: 16 }, (_, j) => allowed(j, abs)).every(Boolean)).toBe(true);
  });
});

describe('sampling keeps original indices', () => {
  it('is the identity when everything fits', () => {
    expect(sampleIndices(5, 96)).toEqual([0, 1, 2, 3, 4]);
  });
  it('maps bins to increasing in-range source indices', () => {
    const idx = sampleIndices(2560, 96);
    expect(idx.length).toBe(96);
    expect(idx[0]).toBe(0);
    expect(idx.every((v, k) => v < 2560 && (k === 0 || v > idx[k - 1]))).toBe(true);
  });
});

describe('exact float32 text', () => {
  it('round-trips to the same float32', () => {
    for (const v of [0.1, 1 / 3, -12.345678, 3.0e-7, 65504]) {
      const x = Math.fround(v);
      expect(Math.fround(parseFloat(f32(x).replace('−', '-')))).toBe(x);
    }
  });
  it('separates masked scores from small ones', () => {
    expect(isMaskedScore(-3.3895313892515355e38)).toBe(true);
    expect(isMaskedScore(-80)).toBe(false);
    expect(f32(-Infinity)).toBe('−∞');
  });
});
