<script lang="ts">
  // The normalized vector branches into raw Q, K, V projections (before QK-norm and RoPE).
  // Each is folded one row per head, so grouped-query sharing is visible: the selected
  // query head's row and the key/value head that serves it are outlined.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, readout, sel } from '../lib/state.svelte';
  import { spec } from '../lib/view';
  import { f32, gqaGroup, kvHeadFor } from '../lib/math';
  import type { Slice } from '../lib/api';

  let { level, w, h }: { level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const D = $derived(s.dims);
  const big = $derived(level === 'focus' || level === 'inspect');
  const q = useSlice(() => spec('q', `0,${sel.pos},:`));
  const k = useSlice(() => spec('k', `0,${sel.pos},:`));
  const v = useSlice(() => spec('v', `0,${sel.pos},:`));
  const kv = $derived(kvHeadFor(sel.head, D.heads, D.kv_heads));
  const group = $derived(gqaGroup(D.heads, D.kv_heads));

  function hover(sl: Slice | null, idx: number | null, kind: string) {
    if (!sl || idx == null) { readout.current = null; return; }
    const head = Math.floor(idx / D.head_dim);
    readout.current = {
      where: `${sel.phase} · layer ${sel.layer} · ${kind}[0, ${sel.pos}, ${idx}]`,
      value: f32(sl.data[idx]),
      note: `${kind === 'q' ? 'query head' : 'kv head'} ${head}, dim ${idx % D.head_dim}`,
    };
  }
  const rowH = $derived(Math.max(1, (h - 130) / (D.heads + 2 * D.kv_heads)));
  const cell = $derived(Math.min(big ? (level === 'inspect' ? 7 : 5) : 2, (w - 34) / D.head_dim, big ? Math.max(1.2, rowH * 0.92) : 99));
</script>

{#if !big}
  <div class="mini">
    {#each [['q', q, 'var(--q)'], ['k', k, 'var(--k)'], ['v', v, 'var(--v)']] as [lab, sl, col]}
      {@const val = (sl as typeof q).value}
      <div class="lane" style:--c={col}>
        <span class="dim"><b>{lab}</b> {val ? val.shape[val.shape.length - 1] : (lab === 'q' ? D.q_width : D.kv_width)}</span>
        <span class="eq">W<sub>{lab}</sub>x</span>
      </div>
    {/each}
  </div>
{:else}
  <div class="grids">
    <figure style:--c="var(--q)">
      <figcaption><b>Q</b> = x̂ W<sub>Q</sub> · {D.hidden} → {D.q_width} = {D.heads} heads × {D.head_dim} · raw, before QK-norm and RoPE</figcaption>
      <VectorGrid data={q.value?.data ?? null} cols={D.head_dim} width={w} maxCell={cell} accent="var(--q)" highlightRows={[sel.head]} rowLabel={(r) => `h${r}`} onhover={(i) => hover(q.value, i, 'q')} />
    </figure>
    <figure style:--c="var(--k)">
      <figcaption><b>K</b> = x̂ W<sub>K</sub> · {D.hidden} → {D.kv_width} = {D.kv_heads} kv heads × {D.head_dim}</figcaption>
      <VectorGrid data={k.value?.data ?? null} cols={D.head_dim} width={w} maxCell={cell} accent="var(--k)" highlightRows={[kv]} rowLabel={(r) => `kv${r}`} onhover={(i) => hover(k.value, i, 'k')} />
    </figure>
    <figure style:--c="var(--v)">
      <figcaption><b>V</b> = x̂ W<sub>V</sub> · {D.hidden} → {D.kv_width} = {D.kv_heads} kv heads × {D.head_dim}</figcaption>
      <VectorGrid data={v.value?.data ?? null} cols={D.head_dim} width={w} maxCell={cell} accent="var(--v)" highlightRows={[kv]} rowLabel={(r) => `kv${r}`} onhover={(i) => hover(v.value, i, 'v')} />
    </figure>
    <p class="gqa">Query head <b>h{sel.head}</b> reads key/value head <b>kv{kv}</b> — {D.heads} query heads share {D.kv_heads} kv heads, {group} per group.</p>
  </div>
{/if}

<style>
  .mini { display: flex; flex-direction: column; justify-content: space-around; height: 100%; }
  .lane { display: flex; flex-direction: column; gap: 4px; border-left: 2px solid var(--c); border-radius: 1px; }
  .dim { font: var(--fs-11)/1 var(--mono); color: var(--fg-3); padding-left: 4px; }
  .dim b { color: var(--c); font-weight: 500; }
  .eq { padding-left: 4px; font: 500 var(--fs-12)/1 var(--math); color: var(--fg-1); }
  .grids { display: flex; flex-direction: column; gap: 12px; }
  figure { margin: 0; display: flex; flex-direction: column; gap: 4px; }
  figcaption { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); }
  figcaption b { color: var(--c); font-weight: 600; }
  .gqa { margin: 4px 0 0; font: var(--fs-13)/20px var(--sans); color: var(--fg-2); }
  .gqa b { color: var(--fg-1); font-family: var(--mono); font-weight: 500; }
</style>
