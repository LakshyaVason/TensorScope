<script lang="ts">
  // One captured vector, folded into rows for display. Every cell is one stored value;
  // hover reports the exact source index and float32 value. Folding is display only.
  // strip: one row, one stored value per CSS pixel (sampled, never averaged) for overview blocks.
  import { absRange, sampleIndices, short } from '../lib/math';
  import { diverging } from '../lib/color';
  import { ui } from '../lib/state.svelte';

  let {
    data, cols, width, maxCell = 10, range = undefined, rowLabel = undefined,
    highlightRows = [], accent = 'var(--fg-2)', onhover = undefined, height = $bindable(0), cellH = undefined, strip = false,
  }: {
    data: Float32Array | null; cols: number; width: number; maxCell?: number; range?: number;
    rowLabel?: (r: number) => string; highlightRows?: number[]; accent?: string;
    onhover?: (k: number | null) => void; height?: number; cellH?: number; strip?: boolean;
  } = $props();

  let canvas: HTMLCanvasElement;
  const labelW = $derived(rowLabel ? 30 : 0);
  // display cell n shows stored value src(n); identity unless strip mode samples
  const idx = $derived(strip && data ? sampleIndices(data.length, Math.max(1, Math.floor(width - labelW))) : null);
  const src = (n: number) => (idx ? idx[n] : n);
  const nCells = $derived(idx ? idx.length : (data?.length ?? 0));
  const nc = $derived(idx ? Math.max(1, idx.length) : cols);
  const rows = $derived(data ? Math.ceil(nCells / nc) : 0);
  const cell = $derived(idx ? (width - labelW) / nc : Math.max(1, Math.min(maxCell, (width - labelW) / cols)));
  const ch = $derived(cellH ?? (idx ? 12 : cell));
  $effect(() => { height = Math.ceil(rows * ch); });
  const r = $derived(range ?? (data ? absRange(data) : 1));
  let hoverK = $state<number | null>(null);

  $effect(() => {
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const w = nc * cell, h = rows * ch;
    canvas.width = Math.ceil(w * dpr); canvas.height = Math.ceil(h * dpr);
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const theme = ui.theme;
    for (let n = 0; n < nCells; n++) {
      g.fillStyle = diverging(theme, data[src(n)], r);
      g.fillRect((n % nc) * cell, Math.floor(n / nc) * ch, Math.ceil(cell), Math.ceil(ch));
    }
    g.strokeStyle = accent.startsWith('var') ? getComputedStyle(canvas).getPropertyValue(accent.slice(4, -1)) : accent;
    g.lineWidth = 1.5;
    for (const row of highlightRows) g.strokeRect(0.75, row * ch + 0.75, w - 1.5, ch - 1.5);
    if (hoverK != null) {
      const ink = getComputedStyle(canvas).getPropertyValue('--ink');
      const hx = (hoverK % nc) * cell, hy = Math.floor(hoverK / nc) * ch;
      if (!strip) {
        // crosshair: the hovered cell's display row and column, tinted at low alpha
        g.fillStyle = ink; g.globalAlpha = 0.12;
        g.fillRect(0, hy, w, ch); g.fillRect(hx, 0, Math.max(cell, 1), h);
        g.globalAlpha = 1;
      }
      g.strokeStyle = ink; g.lineWidth = 1;
      g.strokeRect(hx + 0.5, hy + 0.5, Math.max(cell, 1) - 1, ch - 1);
    }
  });

  function move(e: MouseEvent) {
    if (!data) return;
    const b = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - b.left) / cell), rr = Math.floor((e.clientY - b.top) / ch);
    const n = rr * nc + c;
    hoverK = c >= 0 && c < nc && n >= 0 && n < nCells ? n : null;
    onhover?.(hoverK == null ? null : src(hoverK));
  }
  function leave() { hoverK = null; onhover?.(null); }
</script>

<div class="vg" style:padding-left="{labelW}px">
  {#if rowLabel && cell >= 7}
    {#each Array(rows) as _, rr}
      <span class="rl" class:hl={highlightRows.includes(rr)} style:top="{rr * ch}px" style:height="{ch}px" style:font-size="{Math.min(11, ch)}px">{rowLabel(rr)}</span>
    {/each}
  {/if}
  <!-- strip keeps its box while the slice loads (an unsized canvas defaults to 300x150) -->
  <canvas bind:this={canvas} class:strip style:width={strip ? `${Math.max(1, width - labelW)}px` : undefined} style:height={strip ? `${ch}px` : undefined} onmousemove={move} onmouseleave={leave}
    title={strip && data ? `${nCells < data.length ? `${nCells} of ${data.length} stored values, evenly sampled` : `${data.length} stored values`} · colour clamped at ±${short(r)} (99th percentile of |x|)` : undefined}></canvas>
</div>

<style>
  .vg { position: relative; line-height: 0; }
  canvas { display: block; cursor: crosshair; image-rendering: pixelated; }
  .rl { position: absolute; left: 0; width: 28px; text-align: right; color: var(--fg-3); font: 400 var(--fs-11)/1 var(--mono); font-variant-numeric: tabular-nums; display: flex; align-items: center; justify-content: flex-end; }
  canvas.strip { outline: 1px solid var(--line-2); }
  .rl.hl { color: var(--fg-1); font-weight: 500; }
</style>
