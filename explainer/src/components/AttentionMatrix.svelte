<script lang="ts">
  // One head's full attention matrix: rows = query positions, columns = key positions.
  // Above the diagonal is the causal mask (hatched). When the matrix exceeds the space,
  // rows/columns are sampled and every drawn cell keeps its source (i, j).
  import { allowed, absoluteQuery, isMaskedScore, sampleIndices, absRange } from '../lib/math';
  import { diverging, sequential } from '../lib/color';
  import { ui } from '../lib/state.svelte';

  let {
    values, queryLen, keyLen, mode, qLabels, kLabels, size, selRow, pinKey = null,
    onhover = undefined, onpin = undefined,
  }: {
    values: Float32Array | null; queryLen: number; keyLen: number; mode: 'scores' | 'weights';
    qLabels: string[]; kLabels: string[]; size: { w: number; h: number }; selRow: number; pinKey?: number | null;
    onhover?: (c: { i: number; j: number } | null) => void; onpin?: (c: { i: number; j: number }) => void;
  } = $props();

  let canvas: HTMLCanvasElement;
  const showLabels = $derived(size.w > 240);
  const left = $derived(showLabels ? 86 : 0);
  const top = $derived(showLabels ? 58 : 0);
  const cell = $derived(Math.max(1, Math.floor(Math.min(24, (size.w - left) / keyLen, (size.h - top) / queryLen))));
  const rowsIdx = $derived(sampleIndices(queryLen, Math.max(1, Math.floor((size.h - top) / Math.max(cell, 2)))));
  const colsIdx = $derived(sampleIndices(keyLen, Math.max(1, Math.floor((size.w - left) / Math.max(cell, 2)))));
  const range = $derived(values && mode === 'scores' ? absRange(values.filter((v) => !isMaskedScore(v))) : 1);
  let hov = $state<{ r: number; c: number } | null>(null);
  // last hovered cell keeps the overlays placed while they fade out
  let last = $state({ r: 0, c: 0 });
  $effect(() => { if (hov) last = hov; });

  $effect(() => {
    if (!canvas || !values) return;
    const dpr = window.devicePixelRatio || 1;
    const w = colsIdx.length * cell, h = rowsIdx.length * cell;
    canvas.width = Math.ceil(w * dpr); canvas.height = Math.ceil(h * dpr);
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
    const g = canvas.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cs = getComputedStyle(canvas);
    const masked = cs.getPropertyValue('--masked');
    const theme = ui.theme;
    rowsIdx.forEach((i, r) => {
      const abs = absoluteQuery(i, queryLen, keyLen);
      colsIdx.forEach((j, c) => {
        const x = c * cell, y = r * cell;
        if (!allowed(j, abs)) {
          g.fillStyle = cs.getPropertyValue('--bg-2'); g.fillRect(x, y, cell, cell);
          if (cell >= 5) { g.strokeStyle = masked; g.lineWidth = 0.8; g.beginPath(); g.moveTo(x, y + cell); g.lineTo(x + cell, y); g.stroke(); }
          return;
        }
        const v = values[i * keyLen + j];
        g.fillStyle = mode === 'weights' ? sequential(theme, v) : diverging(theme, v, range);
        g.fillRect(x, y, Math.ceil(cell), Math.ceil(cell));
      });
    });
    const selR = rowsIdx.indexOf(selRow);
    g.lineWidth = 1.5;
    g.strokeStyle = cs.getPropertyValue('--sel');
    if (selR >= 0) g.strokeRect(0.75, selR * cell + 0.75, w - 1.5, cell - 1.5);
    const pinC = pinKey == null ? -1 : colsIdx.indexOf(pinKey);
    if (selR >= 0 && pinC >= 0) { g.strokeStyle = cs.getPropertyValue('--fg-1'); g.lineWidth = 2; g.strokeRect(pinC * cell + 1, selR * cell + 1, cell - 2, cell - 2); }
  });

  function at(e: MouseEvent) {
    const b = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - b.left) / cell), r = Math.floor((e.clientY - b.top) / cell);
    return r >= 0 && r < rowsIdx.length && c >= 0 && c < colsIdx.length ? { r, c } : null;
  }
  function move(e: MouseEvent) {
    hov = at(e);
    onhover?.(hov ? { i: rowsIdx[hov.r], j: colsIdx[hov.c] } : null);
  }
  function click(e: MouseEvent) {
    const p = at(e);
    if (p) onpin?.({ i: rowsIdx[p.r], j: colsIdx[p.c] });
  }
</script>

<div class="am" style:padding-left="{left}px" style:padding-top="{top}px">
  {#if showLabels && cell >= 9}
    {#each colsIdx as j, c}
      <span class="kl" class:on={j === pinKey || (hov && hov.c === c)} style:left="{left + c * cell + cell / 2}px" style:top="{top - 4}px">{kLabels[j]}</span>
    {/each}
    {#each rowsIdx as i, r}
      <span class="ql" class:on={i === selRow || (hov && hov.r === r)} style:top="{top + r * cell}px" style:height="{cell}px" style:width="{left - 6}px">{qLabels[i]}</span>
    {/each}
    <span class="axis-k" style:left="{left}px">key j →</span>
    <span class="axis-q" style:top="{top - 14}px">query i ↓</span>
  {/if}
  <canvas bind:this={canvas} onmousemove={move} onmouseleave={() => { hov = null; onhover?.(null); }} onclick={click}></canvas>
  <!-- hover overlays: row band, column band, cell outline; only opacity animates -->
  <span class="band" class:on={hov} style:left="{left}px" style:top="{top + last.r * cell}px" style:width="{colsIdx.length * cell}px" style:height="{cell}px"></span>
  <span class="band" class:on={hov} style:left="{left + last.c * cell}px" style:top="{top}px" style:width="{cell}px" style:height="{rowsIdx.length * cell}px"></span>
  <span class="cellbox" class:on={hov} style:left="{left + last.c * cell}px" style:top="{top + last.r * cell}px" style:width="{cell}px" style:height="{cell}px"></span>
</div>

<style>
  .am { position: relative; line-height: 0; }
  canvas { display: block; cursor: crosshair; outline: 1px solid var(--line-2); image-rendering: pixelated; }
  .kl { position: absolute; transform-origin: 0 100%; transform: rotate(-55deg); font: var(--fs-11) var(--mono); color: var(--fg-3); white-space: pre; line-height: 1; transition: color var(--dur-fast) var(--ease); }
  .ql { position: absolute; left: 0; display: flex; align-items: center; justify-content: flex-end; font: var(--fs-11) var(--mono); color: var(--fg-3); white-space: pre; overflow: hidden; line-height: 1; transition: color var(--dur-fast) var(--ease); }
  .kl.on, .ql.on { color: var(--ink); }
  .axis-k, .axis-q { position: absolute; font: 500 var(--fs-11) var(--sans); color: var(--fg-3); line-height: 1; }
  .band, .cellbox { position: absolute; pointer-events: none; opacity: 0; transition: opacity var(--dur-fast) var(--ease); }
  .band { background: var(--ink); }
  .band.on { opacity: 0.08; }
  .cellbox { box-shadow: inset 0 0 0 1px var(--ink); }
  .cellbox.on { opacity: 1; }
  .axis-k { top: 0; }
  .axis-q { left: 0; }
</style>
