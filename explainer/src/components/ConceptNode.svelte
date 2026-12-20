<script lang="ts">
  // Operations the architecture performs whose results this capture does not keep.
  // Drawn as structure with real widths; no numbers are shown because none were stored.
  import { data } from '../lib/state.svelte';
  let { op, level }: { op: 'add_attn' | 'mlp'; level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const A = $derived(s.architecture);
  const big = $derived(level === 'focus' || level === 'inspect');
</script>

{#if !big}
  <div class="mini">{#if op === 'add_attn'}+{:else}<small>not retained<br />by this capture</small>{/if}</div>
{:else if op === 'add_attn'}
  <div class="c">
    <p class="eq">x′ = x + u</p>
    <p>x — the residual stream entering layer, captured as the previous layer output (or the embedding).</p>
    <p>u — attention_output, captured.</p>
    <p class="none">x′ itself is not retained by this capture. It is the input to the second RMSNorm and the residual that the MLP update is added to.</p>
  </div>
{:else}
  <div class="c">
    {#if A.available}
      <div class="pipe">
        <span>RMSNorm</span><span class="ar">→</span>
        <span class="split"><span>gate_proj {s.dims.hidden}→{A.intermediate_size} → {A.hidden_act}</span><span>up_proj {s.dims.hidden}→{A.intermediate_size}</span></span>
        <span class="ar">⊙ →</span><span>down_proj {A.intermediate_size}→{s.dims.hidden}</span>
      </div>
      <p class="src">Read from the model class ({A.model_type}) on the meta device: modules {A.mlp_modules?.join(', ')}.</p>
    {:else}
      <p class="none">Architecture detail unavailable: {A.reason}</p>
    {/if}
    <p class="none">No MLP intermediate is retained by this capture. Its effect is included in layer_output.</p>
  </div>
{/if}

<style>
  .mini { height: 100%; display: flex; align-items: center; justify-content: center; font: 300 22px var(--sans); color: var(--fg-2); }
  .mini small { font: 11px var(--sans); color: var(--fg-3); text-align: center; }
  .c { font: 12px/1.5 var(--sans); color: var(--fg-2); max-width: 560px; }
  .c p { margin: 0 0 8px; }
  .eq { font: 16px var(--serif) !important; color: var(--fg-1); }
  .none { color: var(--fg-3); border-left: 2px dashed var(--line-2); padding-left: 8px; }
  .pipe { display: flex; align-items: center; gap: 8px; font: 12px var(--mono); color: var(--fg-1); margin-bottom: 8px; flex-wrap: wrap; }
  .pipe > span:not(.ar), .split > span { border: 1px dashed var(--line-2); padding: 4px 8px; border-radius: 4px; }
  .split { display: flex; flex-direction: column; gap: 4px; }
  .ar { color: var(--fg-3); }
  .src { font-size: 11px; color: var(--fg-3); }
</style>
