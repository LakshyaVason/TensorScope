import type { Content, Summary } from './api';
import { absoluteQuery } from './math';

export type Level = 'overview' | 'focus' | 'inspect';
export type Phase = 'prefill' | 'generated';

/** The single selection every view reads. Changing it never touches stored data. */
export const sel = $state({
  run: '' as string,
  phase: 'prefill' as Phase,
  pos: 0, // query row within the phase (prefill: token position; generated: 0)
  layer: 0,
  head: 0,
  op: null as string | null,
  level: 'overview' as Level,
  key: null as number | null, // pinned key position
  hoverKey: null as number | null,
});

export const ui = $state({
  theme: 'light' as 'dark' | 'light',
  motion: true,
  playing: false,
  speed: 1,
  // Arrival screen: once per browser session, always with ?intro=1, never with ?intro=0.
  intro: typeof location === 'undefined' ? false
    : new URLSearchParams(location.search).get('intro') === '1'
      || (new URLSearchParams(location.search).get('intro') !== '0' && !sessionStorage.getItem('ts-intro-seen') && !localStorage.getItem('ts-intro-off')),
});

export const data = $state({ summary: null as Summary | null, content: null as Content | null, error: '' });

export type Readout = { where: string; value: string; note?: string } | null;
export const readout = $state({ current: null as Readout, pinned: null as Readout });

/** Geometry of the current phase, all read off the capture. */
export function geometry(s: Summary, phase: Phase) {
  const T = s.dims.prompt_len;
  const queryLen = phase === 'prefill' ? T : 1;
  const keyLen = phase === 'prefill' ? T : T + 1;
  return { T, queryLen, keyLen };
}

export function queryAbs(s: Summary): number {
  const g = geometry(s, sel.phase);
  return absoluteQuery(sel.pos, g.queryLen, g.keyLen);
}

/** Token text at an absolute position: prompt tokens, then the first generated token. */
export function tokenAt(s: Summary, abs: number) {
  return abs < s.dims.prompt_len ? s.prompt_tokens[abs] : s.generated_tokens[abs - s.dims.prompt_len];
}

export function visible(text: string | null): string {
  if (text == null) return '…'; // tokenizer unavailable: callers that know the id show #id
  if (text === '') return '∅';
  const t = text.replace(/\r?\n/g, '⏎').replace(/\t/g, '⇥');
  return t.trim() ? t.replace(/^ /, '·') : t.replace(/ /g, '·');
}
