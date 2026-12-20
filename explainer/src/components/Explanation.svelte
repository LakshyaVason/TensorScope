<script lang="ts">
  import katex from 'katex';
  import 'katex/dist/katex.min.css';
  import { data, sel } from '../lib/state.svelte';
  const op = $derived(data.content?.operations.find((o) => o.id === sel.op) ?? null);
  const tex = (t: string, display = false) => katex.renderToString(t, { throwOnError: false, displayMode: display });
  const tier = $derived(op ? data.content!.evidence[op.tier] : null);
  let deeper = $state(false);
  $effect(() => { void sel.op; deeper = false; });
</script>

<aside class="panel">
  {#if !op}
    <h2>Follow one token through a real model</h2>
    <p>The strip above is the exact input the model received. Pick any position; everything in the diagram then shows what happened to that one position.</p>
    <p>The diagram is one decoder layer. Its spine is the <b>residual stream</b>: a vector per position that every layer reads, adds to, and passes on. Branches leave it, compute something, and merge back.</p>
    <p>Click a block to open it. <b>Focus</b> shows what goes in, what is computed and what comes out. <b>Inspect</b> shows the captured numbers.</p>
    <p class="muted">Play sends the selected token through the layer, then the next. Playback speed is for reading; it is not GPU timing.</p>
  {:else}
    <h2>{op.title}</h2>
    <dl>
      <dt>In</dt><dd>{op.enters}</dd>
      <dt>Does</dt><dd>{op.does}</dd>
      <dt>Out</dt><dd>{op.leaves}</dd>
      <dt>Why</dt><dd>{op.why}</dd>
      <dt>Next</dt><dd>{op.next}</dd>
    </dl>
    <div class="math">{@html tex(op.tex, true)}</div>
    <table class="vars"><tbody>
      {#each op.vars as [sym, meaning]}
        <tr><td>{@html tex(sym)}</td><td>{meaning}</td></tr>
      {/each}
    </tbody></table>
    <button class="more" onclick={() => (deeper = !deeper)} aria-expanded={deeper}>{deeper ? 'Hide the detail' : 'The detail behind this step'}</button>
    {#if deeper}<p class="deep">{op.deeper}</p>{/if}
    {#if tier}<p class="tier t-{op.tier}"><b>{op.tier === 'conceptual' && op.id === 'weighted' ? 'Observed inputs, conceptual result' : tier.label}.</b> {tier.text}</p>{/if}
  {/if}
</aside>

<style>
  .panel { padding: 16px 20px 24px; overflow-y: auto; border-left: 1px solid var(--line-1); font: 13px/1.6 var(--sans); color: var(--fg-2); }
  h2 { font: 500 16px/1.3 var(--sans); color: var(--fg-1); margin: 0 0 12px; }
  p { margin: 0 0 12px; }
  b { color: var(--fg-1); font-weight: 500; }
  .muted { color: var(--fg-3); font-size: 12px; }
  dl { display: grid; grid-template-columns: 44px 1fr; gap: 8px 12px; margin: 0 0 16px; }
  dt { font: 500 11px/1.9 var(--sans); color: var(--fg-3); }
  dd { margin: 0; }
  .math { padding: 8px 0; color: var(--fg-1); overflow-x: auto; overflow-y: hidden; border-top: 1px solid var(--line-1); border-bottom: 1px solid var(--line-1); margin-bottom: 12px; }
  .vars { border-collapse: collapse; font-size: 12px; margin-bottom: 12px; }
  .vars td { padding: 4px 12px 4px 0; vertical-align: top; }
  .vars td:first-child { color: var(--fg-1); white-space: nowrap; }
  .more { all: unset; cursor: pointer; font: 12px var(--sans); color: var(--fg-2); text-decoration: underline; text-decoration-color: var(--line-2); text-underline-offset: 4px; }
  .more:hover { color: var(--fg-1); }
  .deep { margin-top: 8px; }
  .tier { margin-top: 16px; font-size: 12px; color: var(--fg-3); border-left: 2px solid var(--line-2); padding-left: 12px; }
  .t-conceptual { border-left-style: dashed; }
</style>
