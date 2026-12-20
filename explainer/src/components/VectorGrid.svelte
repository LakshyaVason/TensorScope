<script lang="ts">
  // One captured vector, folded into rows for display. Every cell is one stored value;
  // hover reports the exact source index and float32 value. Folding is display only.
  import { absRange } from '../lib/math';
  import { diverging } from '../lib/color';
  import { ui } from '../lib/state.svelte';

  let {
    data, cols, width, maxCell = 10, range = undefined, rowLabel = undefined,
    highlightRows = [], accent = 'var(--fg-2)', onhover = undefined, height = $bindable(0), cellH = undefined,
  }: {
    data: Float32Array | null; cols: number; width: number; maxCell?: number; range?: number;
    rowLabel?: (r: number) => string; highlightRows?: number[]; accent?: string;
    onhover?: (k: number | null) => void; height?: number; cellH?: number;
  } = $props();

  let canvas: HTMLCanvasElement;
  const labelW = $derived(rowLabel ? 30 : 0);
  const rows = $derived(data ? Math.ceil(data.length / cols) : 0);
  const cell = $derived(Math.max(1, Math.min(maxCell, (width - labelW) / cols)));
  const ch = $derived(cellH ?? cell);
  $effect(() => { height = Math.ceil(rows * ch); });
  const r = $derived(range ?? (data ? absRange(data) : 1));
  let hoverK = $state<number | null>(null);

  $effect(() => {
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const w = cols * cell, h = rows * ch;
    canvas.width = Math.ceil(w * dpr); canvas.height = Math.ceil(h * dpr);
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const theme = ui.theme;
    for (let k = 0; k < data.length; k++) {
      g.fillStyle = diverging(theme, data[k], r);
      g.fillRect((k % cols) * cell, Math.floor(k / cols) * ch, Math.ceil(cell), Math.ceil(ch));
    }
    g.strokeStyle = accent.startsWith('var') ? getComputedStyle(canvas).getPropertyValue(accent.slice(4, -1)) : accent;
    g.lineWidth = 1.5;
    for (const row of highlightRows) g.strokeRect(0.75, row * ch + 0.75, w - 1.5, ch - 1.5);
    if (hoverK != null) {
      g.strokeStyle = getComputedStyle(canvas).getPropertyValue('--fg-1');
      g.strokeRect((hoverK % cols) * cell, Math.floor(hoverK / cols) * ch, cell, ch);
    }
  });

  function move(e: MouseEvent) {
    if (!data) return;
    const b = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - b.left) / cell), rr = Math.floor((e.clientY - b.top) / ch);
    const k = rr * cols + c;
    hoverK = c >= 0 && c < cols && k >= 0 && k < data.length ? k : null;
    onhover?.(hoverK);
  }
  function leave() { hoverK = null; onhover?.(null); }
</script>

<div class="vg" style:padding-left="{labelW}px">
  {#if rowLabel && cell >= 7}
    {#each Array(rows) as _, rr}
      <span class="rl" class:hl={highlightRows.includes(rr)} style:top="{rr * cell}px" style:height="{cell}px" style:font-size="{Math.min(10, cell)}px">{rowLabel(rr)}</span>
    {/each}
  {/if}
  <canvas bind:this={canvas} onmousemove={move} onmouseleave={leave}></canvas>
</div>

<style>
  .vg { position: relative; line-height: 0; }
  canvas { display: block; cursor: crosshair; image-rendering: pixelated; }
  .rl { position: absolute; left: 0; width: 28px; text-align: right; color: var(--fg-3); font: 500 10px/1 var(--mono); display: flex; align-items: center; justify-content: flex-end; }
  .rl.hl { color: var(--fg-1); }
</style>
