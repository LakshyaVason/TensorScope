<script lang="ts">
  // Every head's attention row for the selected query (captured), then the o_proj output
  // (captured). The concatenation of head outputs between them is not retained.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, geometry, queryAbs, readout, sel, ui } from '../lib/state.svelte';
  import { foldCols, keyLabels, spec } from '../lib/view';
  import { allowed, f32, gqaGroup, short } from '../lib/math';
  import { sequential } from '../lib/color';

  let { level, w, h }: { level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const D = $derived(s.dims);
  const g = $derived(geometry(s, sel.phase));
  const abs = $derived(queryAbs(s));
  const big = $derived(level === 'focus' || level === 'inspect');
  const all = useSlice(() => spec('attention_weights', `0,:,${sel.pos},:`));
  const out = useSlice(() => (big ? spec('attention_output', `0,${sel.pos},:`) : null));
  const group = $derived(gqaGroup(D.heads, D.kv_heads));
  const labels = $derived(keyLabels(s));
  let canvas = $state<HTMLCanvasElement>();
  let hp = $state<{ hh: number; j: number } | null>(null);
  const mapW = $derived(big ? Math.min(w * 0.5, 22 * g.keyLen + 40) : w);
  const cw = $derived((mapW - (big ? 40 : 0)) / g.keyLen);
  const gap = $derived(big ? 3 : 1);
  const ch = $derived(Math.max(1, ((big ? h - 70 : h) - gap * (D.kv_heads - 1)) / D.heads));
  const rowY = (hh: number) => hh * ch + Math.floor(hh / group) * gap;

  $effect(() => {
    if (!canvas || !all.value) return;
    const dpr = window.devicePixelRatio || 1;
    const W = cw * g.keyLen, H = rowY(D.heads - 1) + ch;
    canvas.width = Math.ceil(W * dpr); canvas.height = Math.ceil(H * dpr);
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    const c = canvas.getContext('2d')!;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cs = getComputedStyle(canvas);
    for (let hh = 0; hh < D.heads; hh++) for (let j = 0; j < g.keyLen; j++) {
      c.fillStyle = allowed(j, abs) ? sequential(ui.theme, all.value.data[hh * g.keyLen + j]) : cs.getPropertyValue('--bg-2');
      c.fillRect(j * cw, rowY(hh), Math.ceil(cw), Math.ceil(ch));
    }
    c.strokeStyle = cs.getPropertyValue('--sel'); c.lineWidth = 1.5;
    c.strokeRect(0.75, rowY(sel.head) + 0.75, W - 1.5, ch - 1.5);
    if (hp) {
      const ink = cs.getPropertyValue('--ink');
      c.fillStyle = ink; c.globalAlpha = 0.12;
      c.fillRect(0, rowY(hp.hh), W, ch); c.fillRect(hp.j * cw, 0, cw, H);
      c.globalAlpha = 1; c.strokeStyle = ink; c.lineWidth = 1;
      c.strokeRect(hp.j * cw + 0.5, rowY(hp.hh) + 0.5, cw - 1, ch - 1);
    }
  });

  function at(e: MouseEvent) {
    const b = canvas!.getBoundingClientRect();
    const j = Math.floor((e.clientX - b.left) / cw);
    const y = e.clientY - b.top;
    let hh = -1;
    for (let k = 0; k < D.heads; k++) if (y >= rowY(k) && y < rowY(k) + ch) hh = k;
    return hh >= 0 && j >= 0 && j < g.keyLen ? { hh, j } : null;
  }
  function move(e: MouseEvent) {
    const p = at(e);
    hp = p;
    readout.current = p && all.value ? {
      where: `${sel.phase} · layer ${sel.layer} · attention_weights[0, ${p.hh}, ${sel.pos}, ${p.j}] · head ${p.hh} (kv${Math.floor(p.hh / group)}) → key ${p.j} “${labels[p.j]}”`,
      value: allowed(p.j, abs) ? f32(all.value.data[p.hh * g.keyLen + p.j]) : 'masked',
    } : null;
  }
  const outCols = $derived(foldCols(D.hidden, w - mapW - 70, h - 70, 2));

  // Overview: one bar per head for the selected query. With a pinned key the bar is that head's
  // captured weight on it; otherwise the head's largest allowed weight (the pick is derived).
  const onKey = $derived(sel.key != null && allowed(sel.key, abs) && sel.key < g.keyLen ? sel.key : null);
  const perHead = $derived.by(() => {
    const a = all.value?.data;
    if (!a || a.length !== D.heads * g.keyLen) return null;
    return Array.from({ length: D.heads }, (_, hh) => {
      if (onKey != null) return a[hh * g.keyLen + onKey];
      let m = 0;
      for (let j = 0; j < g.keyLen; j++) if (allowed(j, abs)) m = Math.max(m, a[hh * g.keyLen + j]);
      return m;
    });
  });
  const what = $derived(onKey != null
    ? `attention_weights[0, h, ${sel.pos}, ${onKey}]: each head's captured weight on the pinned key “${labels[onKey]}”`
    : `max over allowed keys of attention_weights[0, h, ${sel.pos}, :]: each head's largest captured weight (the max is derived)`);
  // one vertical bar per head; kv groups get a 2px gap.
  let ph = $state(0);
  const gp = 2;
  const slot = $derived((w - gp * (D.kv_heads - 1)) / D.heads);
  const pos0 = (hh: number) => hh * slot + Math.floor(hh / group) * gp;
  const len = $derived(ph);
  let hb = $state<number | null>(null);
  function barMove(e: MouseEvent) {
    const x = e.clientX - (e.currentTarget as SVGElement).getBoundingClientRect().left;
    let k: number | null = null;
    for (let hh = 0; hh < D.heads; hh++) if (x >= pos0(hh) && x < pos0(hh) + slot) k = hh;
    hb = k;
    readout.current = k == null || !perHead ? null : {
      where: onKey != null
        ? `${sel.phase} · layer ${sel.layer} · attention_weights[0, ${k}, ${sel.pos}, ${onKey}] · head ${k} (kv${Math.floor(k / group)}) → key ${onKey} “${labels[onKey]}”`
        : `${sel.phase} · layer ${sel.layer} · attention_weights[0, ${k}, ${sel.pos}, :] · head ${k} (kv${Math.floor(k / group)})`,
      value: f32(perHead[k]),
      note: onKey != null ? undefined : 'largest allowed weight in the captured row; the pick is derived, the value is captured',
    };
  }
</script>

{#if !big}
  <div class="ov" title={what}>
    <div class="plot" bind:clientHeight={ph}>
    <svg width={w} height={ph} class:dim={hb != null} role="img" aria-label="attention per head for the selected query: {what}"
      onmousemove={barMove} onmouseleave={() => { hb = null; readout.current = null; }}>
      {#if perHead}
        {#each perHead as v, hh}
          {@const p = pos0(hh)}
          {@const b = Math.max(0.75, v * len)}
          <rect class="hb" class:cur={hh === sel.head} class:on={hh === hb} x={p + slot * 0.2} y={len - b} width={Math.max(1, slot * 0.6)} height={b} />
          {#if hh === sel.head}<rect class="ring" x={p + 0.5} y="0.5" width={Math.max(1, slot - 1)} height={Math.max(1, len - 1)} />{/if}
        {/each}
      {/if}
      <line class="base" x1="0" x2={w} y1={len - 0.5} y2={len - 0.5} />
    </svg>
    </div>
    <p class="cap">{#if onKey == null}<span class="derived" title="computed by TensorScope for display">max a per head</span>{:else}a on “{labels[onKey]}” per head{/if}</p>
    <p class="cap">h{sel.head} {#if perHead}{#key perHead[sel.head]}<b class="xf">{short(perHead[sel.head], 2)}</b>{/key}{/if}</p>
  </div>
{:else}
<div class="heads big">
  <figure>
    {#if big}<figcaption>{D.heads} heads × {g.keyLen} keys · query {abs} · groups of {group} share a kv head · click a row</figcaption>{/if}
    <div class="map">
      {#if big}<span class="hl" style:top="{rowY(sel.head)}px" style:height="{ch}px">h{sel.head}</span>{/if}
      <canvas bind:this={canvas} onmousemove={move} onmouseleave={() => { hp = null; readout.current = null; }}
        onclick={(e) => { const p = at(e); if (p) sel.head = p.hh; }}></canvas>
    </div>
  </figure>
  {#if big}
    <div class="merge">
      <span class="concat">concat ‖ heads<br />× W<sub>o</sub></span>
      <span class="note">concatenated head outputs: not retained</span>
    </div>
    <figure>
      <figcaption>attention_output · {D.hidden} · o_proj result</figcaption>
      <VectorGrid data={out.value?.data ?? null} cols={outCols} width={w - mapW - 150} maxCell={level === 'inspect' ? 10 : 6}
        onhover={(k) => { readout.current = k == null || !out.value ? null : { where: `${sel.phase} · layer ${sel.layer} · attention_output[0, ${sel.pos}, ${k}]`, value: f32(out.value.data[k]) }; }} />
    </figure>
  {/if}
</div>
{/if}

<style>
  .ov { display: flex; flex-direction: column; gap: 4px; height: 100%; }
  .plot { flex: 1 1 0; min-height: 0; }
  .ov svg { display: block; overflow: visible; cursor: crosshair; }
  .hb { fill: var(--fg-3); transition: opacity var(--dur-fast) var(--ease), fill var(--dur-fast) var(--ease); }
  .hb.cur { fill: var(--sel); }
  .hb.on { fill: var(--ink); }
  /* hover: the head under the pointer stays full, the others step back */
  svg.dim .hb:not(.on) { opacity: 0.4; }
  .ring { fill: none; stroke: var(--ink); stroke-width: 1; }
  .base { stroke: var(--line-2); stroke-width: 1; }
  .cap { margin: 0; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); }
  .cap b { font: 500 var(--fs-13)/16px var(--mono); color: var(--ink); font-variant-numeric: tabular-nums; }
  .xf { animation: xf var(--dur-slow) var(--ease); }
  @keyframes xf { from { opacity: 0; } }
  .heads { height: 100%; display: flex; align-items: center; justify-content: center; }
  .heads.big { display: grid; grid-template-columns: auto 110px 1fr; align-items: start; gap: 12px; }
  figure { margin: 0; display: flex; flex-direction: column; gap: 8px; }
  figcaption { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); max-width: 340px; }
  .map { position: relative; padding-left: 0; }
  .big .map { padding-left: 34px; }
  .hl { position: absolute; left: 0; width: 30px; font: 500 var(--fs-11) var(--mono); color: var(--sel); display: flex; align-items: center; justify-content: flex-end; }
  canvas { display: block; cursor: pointer; }
  .merge { display: flex; flex-direction: column; align-items: center; gap: 8px; padding-top: 60px; text-align: center; }
  .concat { font: 500 var(--fs-13)/20px var(--math); color: var(--ink); }
  .note { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); border: 1px dashed var(--line-2); border-radius: var(--r-control); padding: 4px 8px; }
</style>
