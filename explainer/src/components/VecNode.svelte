<script lang="ts">
  // embed / norm / layer_out: residual-stream vectors for the selected position.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, readout, sel } from '../lib/state.svelte';
  import { foldCols, layerInputSpec, spec } from '../lib/view';
  import { f32, rms, short } from '../lib/math';
  import type { Slice } from '../lib/api';

  let { op, level, w, h }: { op: 'embed' | 'norm' | 'layer_out'; level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const d = $derived(s.dims.hidden);

  const out = useSlice(() =>
    op === 'embed' ? spec('embedding', `0,${sel.pos},:`, -1)
    : op === 'norm' ? spec('normalized_input', `0,${sel.pos},:`)
    : spec('layer_output', `0,${sel.pos},:`));
  const input = useSlice(() => (op === 'embed' || level === 'overview' || level === 'compact' ? null : layerInputSpec()));
  const update = useSlice(() => (op === 'layer_out' && (level === 'focus' || level === 'inspect') ? spec('attention_output', `0,${sel.pos},:`) : null));

  function hover(sl: Slice | null, k: number | null) {
    if (!sl || k == null) { readout.current = null; return; }
    const sp = sl.spec;
    const lay = sp.layer < 0 ? '' : `layer ${sp.layer} · `;
    readout.current = { where: `${sp.phase} · ${lay}${sp.name}[0, ${sel.pos}, ${k}]`, value: f32(sl.data[k]) };
  }
  const big = $derived(level === 'focus' || level === 'inspect');
  const colW = $derived(op === 'embed' ? w : (w - 120) / (op === 'layer_out' ? 3 : 2));
  const gridH = $derived(h - 56);
  const cols = $derived(foldCols(d, big ? colW : w, big ? gridH : h - 4, big ? 2 : 1));
  const inName = $derived(sel.layer === 0 ? 'embedding' : `layer_output (layer ${sel.layer - 1})`);
</script>

{#if !big}
  <div class="mini">
    <span class="dim">{out.value ? out.value.shape[out.value.shape.length - 1] : d}</span>
    <span class="eq">{#if op === 'embed'}E[token]{:else if op === 'norm'}g · x / rms(x){:else}x + attn + mlp{/if}</span>
    {#if out.value && h >= 64}{@const v = short(rms(out.value.data))}<span class="dim">rms {#key v}<span class="derived xf" title="computed by TensorScope for display">{v}</span>{/key}</span>{/if}
  </div>
{:else if op === 'embed'}
  <div class="one">
    <p class="cap">Row <b>{sel.phase === "prefill" ? s.prompt_tokens[sel.pos].id : s.generated_tokens[0].id}</b> of the embedding table · {d} numbers · folded {cols} per row for display</p>
    <VectorGrid data={out.value?.data ?? null} {cols} width={w} maxCell={level === 'inspect' ? 14 : 9} onhover={(k) => hover(out.value, k)} />
    <p class="cap">range {out.value ? short(Math.min(...out.value.data)) : '…'} to {out.value ? short(Math.max(...out.value.data)) : '…'} · RMS {out.value ? short(rms(out.value.data)) : '…'} <span class="derived">derived</span></p>
  </div>
{:else}
  <div class="flow" style:--cols={op === 'layer_out' ? 3 : 2}>
    <figure>
      <figcaption>in · {inName}</figcaption>
      <VectorGrid data={input.value?.data ?? null} {cols} width={colW} maxCell={level === 'inspect' ? 12 : 7} onhover={(k) => hover(input.value, k)} />
      <figcaption class="num">RMS {input.value ? short(rms(input.value.data)) : '…'} <span class="derived">derived</span></figcaption>
    </figure>
    {#if op === 'layer_out'}
      <figure>
        <figcaption>attention update · attention_output</figcaption>
        <VectorGrid data={update.value?.data ?? null} {cols} width={colW} maxCell={level === 'inspect' ? 12 : 7} onhover={(k) => hover(update.value, k)} />
        <figcaption class="note">+ MLP update (not retained)</figcaption>
      </figure>
    {/if}
    <figure>
      <figcaption>out · {op === 'norm' ? 'normalized_input' : 'layer_output'}</figcaption>
      <VectorGrid data={out.value?.data ?? null} {cols} width={colW} maxCell={level === 'inspect' ? 12 : 7} onhover={(k) => hover(out.value, k)} />
      <figcaption class="num">RMS {out.value ? short(rms(out.value.data)) : '…'} <span class="derived">derived</span></figcaption>
    </figure>
  </div>
{/if}

<style>
  .mini { display: flex; flex-direction: column; justify-content: safe center; gap: 4px; overflow: hidden; height: 100%; }
  /* lines that do not fit wrap into a second full-width column, which overflow hides whole */
  .mini { flex-wrap: wrap; align-content: flex-start; }
  .mini > * { width: 100%; }
  .mini .derived { font: 500 var(--fs-12)/1 var(--mono); color: var(--fg-1); font-variant-numeric: tabular-nums; }
  .dim { font: var(--fs-11)/1 var(--mono); color: var(--fg-3); }
  .eq { font: 500 var(--fs-12)/14px var(--math); color: var(--fg-1); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; order: -1; } /* the formula survives clipping first */
  .xf { animation: xf var(--dur-slow) var(--ease); }
  @keyframes xf { from { opacity: 0; } }

  .one { display: flex; flex-direction: column; gap: 8px; }
  .flow { display: grid; grid-template-columns: repeat(var(--cols), 1fr); gap: 28px; align-items: start; position: relative; }
  .flow figure + figure::before { content: '→'; position: absolute; margin-left: -22px; margin-top: 40px; color: var(--fg-3); font: var(--fs-16)/1 var(--sans); }
  figure { margin: 0; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  figcaption, .cap { font: var(--fs-12)/16px var(--sans); color: var(--fg-3); margin: 0; }
  .cap b { font: 500 var(--fs-13)/16px var(--mono); color: var(--ink); font-variant-numeric: tabular-nums; }
  .num { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .note { color: var(--fg-3); }
</style>
