<script lang="ts">
  // Every head's attention row for the selected query (captured), then the o_proj output
  // (captured). The concatenation of head outputs between them is not retained.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, geometry, queryAbs, readout, sel, ui } from '../lib/state.svelte';
  import { foldCols, keyLabels, spec } from '../lib/view';
  import { allowed, f32, gqaGroup } from '../lib/math';
  import { sequential } from '../lib/color';

  let { level, w, h }: { level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const D = $derived(s.dims);
  const g = $derived(geometry(s, sel.phase));
  const abs = $derived(queryAbs(s));
  const all = useSlice(() => spec('attention_weights', `0,:,${sel.pos},:`));
  const out = useSlice(() => spec('attention_output', `0,${sel.pos},:`));
  const group = $derived(gqaGroup(D.heads, D.kv_heads));
  const labels = $derived(keyLabels(s));
  let canvas = $state<HTMLCanvasElement>();
  let hp = $state<{ hh: number; j: number } | null>(null);
  const mapW = $derived(Math.min(w * 0.5, 22 * g.keyLen + 40));
  const cw = $derived((mapW - 40) / g.keyLen);
  const gap = 3;
  const ch = $derived(Math.max(1, (h - 70 - gap * (D.kv_heads - 1)) / D.heads));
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
</script>

<div class="heads">
  <figure>
    <figcaption>{D.heads} heads × {g.keyLen} keys · query {abs} · groups of {group} share a kv head · click a row</figcaption>
    <div class="map">
      <span class="hl" style:top="{rowY(sel.head)}px" style:height="{ch}px">h{sel.head}</span>
      <canvas bind:this={canvas} onmousemove={move} onmouseleave={() => { hp = null; readout.current = null; }}
        onclick={(e) => { const p = at(e); if (p) sel.head = p.hh; }}></canvas>
    </div>
  </figure>
    <div class="merge">
      <span class="concat">concat ‖ heads<br />× W<sub>o</sub></span>
      <span class="note">concatenated head outputs: not retained</span>
    </div>
    <figure>
      <figcaption>attention_output · {D.hidden} · o_proj result</figcaption>
      <VectorGrid data={out.value?.data ?? null} cols={outCols} width={w - mapW - 150} maxCell={level === 'inspect' ? 10 : 6}
        onhover={(k) => { readout.current = k == null || !out.value ? null : { where: `${sel.phase} · layer ${sel.layer} · attention_output[0, ${sel.pos}, ${k}]`, value: f32(out.value.data[k]) }; }} />
    </figure>
</div>

<style>
  .heads { display: grid; grid-template-columns: auto 110px 1fr; align-items: start; gap: 12px; }
  figure { margin: 0; display: flex; flex-direction: column; gap: 8px; }
  figcaption { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); max-width: 340px; }
  .map { position: relative; padding-left: 34px; }
  .hl { position: absolute; left: 0; width: 30px; font: 500 var(--fs-11) var(--mono); color: var(--sel); display: flex; align-items: center; justify-content: flex-end; }
  canvas { display: block; cursor: pointer; }
  .merge { display: flex; flex-direction: column; align-items: center; gap: 8px; padding-top: 60px; text-align: center; }
  .concat { font: 500 var(--fs-13)/20px var(--math); color: var(--ink); }
  .note { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); border: 1px dashed var(--line-2); border-radius: var(--r-control); padding: 4px 8px; }
</style>
