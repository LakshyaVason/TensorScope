<script lang="ts">
  // One query row of one head, key positions left to right, aligned with token labels.
  // `mode` morphs the same bars from captured scores to captured weights. Masked keys are
  // drawn as forbidden (hatched), never as a short bar.
  import { Tween } from 'svelte/motion';
  import { cubicInOut } from 'svelte/easing';
  import { allowed, short } from '../lib/math';
  import { diverging, sequential } from '../lib/color';
  import { ui } from '../lib/state.svelte';

  let {
    scores: rawScores, weights: rawWeights, absQ, labels, width, height, mode = 'weights', pinned = null, hover = null,
    vColor = null, onhover = undefined, onpin = undefined, compact = false, peak = null, bare = false,
  }: {
    scores: Float32Array | null; weights: Float32Array | null; absQ: number; labels: string[];
    width: number; height: number; mode?: 'scores' | 'weights'; pinned?: number | null; hover?: number | null;
    vColor?: string | null; onhover?: (j: number | null) => void; onpin?: (j: number) => void; compact?: boolean; peak?: number | null; bare?: boolean;
  } = $props();

  const t = new Tween(0, { duration: 900, easing: cubicInOut });
  $effect(() => { t.set(mode === 'weights' ? 1 : 0, { duration: ui.motion ? 900 : 0 }); });

  const n = $derived(labels.length);
  // A slice for the previous selection can still be in hand while labels already describe
  // the new one (e.g. prefill -> generated adds a key). Never draw a mismatched pair.
  const scores = $derived(rawScores && rawScores.length === n ? rawScores : null);
  const weights = $derived(rawWeights && rawWeights.length === n ? rawWeights : null);
  const labelH = $derived(compact || bare ? 0 : n > 14 ? 54 : 22);
  const valueH = $derived(compact ? 0 : 14);
  const plotH = $derived(Math.max(10, height - labelH - valueH - 4));
  const colW = $derived(width / Math.max(1, n));

  const ok = $derived(Array.from({ length: n }, (_, j) => allowed(j, absQ)));
  const sRange = $derived.by(() => {
    if (!scores) return [0, 1];
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < n; j++) if (ok[j]) { lo = Math.min(lo, scores[j]); hi = Math.max(hi, scores[j]); }
    lo = Math.min(lo, 0); hi = Math.max(hi, 0);
    return [lo, hi === lo ? lo + 1 : hi];
  });
  // scores on a linear axis including zero; weights on a fixed 0..1 axis
  function scoreBar(j: number): [number, number] {
    const [lo, hi] = sRange;
    const y = (v: number) => valueH + plotH * (1 - (v - lo) / (hi - lo));
    const a = y(scores![j]), z = y(0);
    return [Math.min(a, z), Math.abs(a - z)];
  }
  function weightBar(j: number): [number, number] {
    const h = plotH * weights![j];
    return [valueH + plotH - h, h];
  }
  function bar(j: number): [number, number] {
    const tt = t.current;
    if (!scores && !weights) return [valueH + plotH, 0];
    if (!scores) return weightBar(j);
    if (!weights) return scoreBar(j);
    const [y0, h0] = scoreBar(j), [y1, h1] = weightBar(j);
    return [y0 + (y1 - y0) * tt, h0 + (h1 - h0) * tt];
  }
  function fill(j: number): string {
    if (vColor && t.current > 0.99) return vColor;
    return t.current > 0.5 && weights ? sequential(ui.theme, Math.max(weights[j], 0.04)) : diverging(ui.theme, scores ? scores[j] : 0, Math.max(Math.abs(sRange[0]), Math.abs(sRange[1])));
  }
  const zeroY = $derived(scores ? valueH + plotH * (1 - (0 - sRange[0]) / (sRange[1] - sRange[0])) : valueH + plotH);
  const pid = `hatch${Math.random().toString(36).slice(2, 7)}`;
  // the bar under the pointer (own) or the one hovered elsewhere (prop); others dim
  let own = $state<number | null>(null);
  const hl = $derived(own ?? hover);
  function enter(j: number | null) { own = j; onhover?.(j); }
</script>

<svg {width} {height} class="ar" class:dim={hl != null} role="img" aria-label="attention row" onmouseleave={() => enter(null)}>
  <defs>
    <pattern id={pid} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="5" class="hatch" />
    </pattern>
  </defs>
  <line class="axis" x1="0" x2={width} y1={t.current > 0.5 ? valueH + plotH : zeroY} y2={t.current > 0.5 ? valueH + plotH : zeroY} />
  {#each labels as lab, j}
    {@const x = j * colW}
    <g class="col" class:pinned={pinned === j} class:hover={hl === j}
       onmouseenter={() => enter(j)} onclick={() => onpin?.(j)} role="button" tabindex="-1" onkeydown={() => {}}>
      <rect class="hit" {x} y="0" width={colW} height={height} />
      {#if ok[j]}
        {@const [y, h] = bar(j)}
        {#if compact}
          <!-- overview: thin printed bars; the peak in ink, the pinned key in amber -->
          <rect class="thin" class:peak={peak === j} x={x + colW * 0.3} {y} width={Math.max(1, colW * 0.4)} height={Math.max(h, 0.75)} />
        {:else}
          <rect class="bar" x={x + Math.max(0.5, colW * 0.22)} {y} width={Math.max(1, colW * 0.56)} height={Math.max(h, 0.75)} fill={fill(j)} />
        {/if}
        {#if !compact && colW >= 30}
          <text class="val" x={x + colW / 2} y={valueH - 3}>{short(t.current > 0.5 && weights ? weights[j] : scores ? scores[j] : 0, colW > 44 ? 3 : 2)}</text>
        {/if}
      {:else if compact}
        <rect class="masked" x={x + colW * 0.3} y={(t.current > 0.5 ? valueH + plotH : zeroY) - 6} width={Math.max(1, colW * 0.4)} height="6" fill="url(#{pid})" />
      {:else}
        <rect class="masked" x={x + colW * 0.22} y={valueH} width={colW * 0.56} height={plotH} fill="url(#{pid})" />
      {/if}
      {#if !compact && !bare}
        <text class="lab" class:rot={n > 14} x={x + colW / 2} y={valueH + plotH + 13}
              transform={n > 14 ? `rotate(-55 ${x + colW / 2} ${valueH + plotH + 9})` : undefined}>{lab}</text>
      {/if}
    </g>
  {/each}
</svg>

<style>
  .ar { display: block; overflow: visible; }
  .axis { stroke: var(--line-2); stroke-width: 1; }
  .hatch { stroke: var(--masked); stroke-width: 1; }
  .masked { stroke: var(--masked); stroke-width: 0.6; stroke-dasharray: 2 2; }
  .hit { fill: transparent; cursor: pointer; transition: fill var(--dur-fast) var(--ease); }
  .col.hover .hit { fill: var(--hover); }
  .col.pinned .hit { fill: var(--pin-bg); }
  .thin, .bar, .masked, .val { transition: opacity var(--dur-fast) var(--ease), fill var(--dur-fast) var(--ease); }
  .thin { fill: var(--fg-3); }
  .thin.peak { fill: var(--ink); }
  .col.hover .thin { fill: var(--ink); }
  .col.pinned .thin { fill: var(--sel); }
  /* hover: the bar under the pointer stays full, the rest step back */
  .ar.dim .col:not(.hover):not(.pinned) .thin,
  .ar.dim .col:not(.hover):not(.pinned) .bar,
  .ar.dim .col:not(.hover):not(.pinned) .masked,
  .ar.dim .col:not(.hover):not(.pinned) .val { opacity: 0.4; }
  .val { font: 500 var(--fs-11) var(--mono); fill: var(--fg-2); text-anchor: middle; font-variant-numeric: tabular-nums; }
  .col.hover .val { fill: var(--ink); }
  .lab { font: var(--fs-11) var(--mono); fill: var(--fg-3); text-anchor: middle; white-space: pre; transition: fill var(--dur-fast) var(--ease); }
  .lab.rot { text-anchor: end; }
  .col.pinned .lab, .col.hover .lab { fill: var(--ink); }
</style>
