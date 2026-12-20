import type { Summary, TensorSpec } from './api';
import { geometry, sel, tokenAt, visible } from './state.svelte';
import { absoluteQuery } from './math';

export const ROLE = { q: 'var(--q)', k: 'var(--k)', v: 'var(--v)' };

/** Display labels for every key position of the current phase. */
export function keyLabels(s: Summary): string[] {
  const { keyLen } = geometry(s, sel.phase);
  return Array.from({ length: keyLen }, (_, j) => visible(tokenAt(s, j)?.text ?? null));
}

export function queryLabels(s: Summary): string[] {
  const { queryLen, keyLen } = geometry(s, sel.phase);
  return Array.from({ length: queryLen }, (_, i) => visible(tokenAt(s, absoluteQuery(i, queryLen, keyLen))?.text ?? null));
}

export function spec(name: string, selector: string, layer = sel.layer): TensorSpec {
  return { run: sel.run, phase: sel.phase, layer, name, sel: selector };
}

/** The residual stream entering layer L at the selected row: the embedding for L = 0,
 *  otherwise the previous layer's stored output. Both are captured tensors. */
export function layerInputSpec(): TensorSpec {
  return sel.layer === 0 ? spec('embedding', `0,${sel.pos},:`, -1) : spec('layer_output', `0,${sel.pos},:`, sel.layer - 1);
}

/** Largest fold width that keeps a vector inside a box. Display only. */
export function foldCols(len: number, w: number, h: number, minCell = 1): number {
  for (const c of [256, 128, 64, 32, 16]) {
    if (len % c) continue;
    const cell = Math.min(w / c, 12);
    if (cell >= minCell && (len / c) * cell <= h) return c;
  }
  return 16;
}

export function where(parts: (string | number)[]): string {
  return parts.join(' · ');
}
