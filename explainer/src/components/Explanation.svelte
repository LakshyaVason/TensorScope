<script lang="ts">
  import katex from 'katex';
  import 'katex/dist/katex.min.css';
  import { data, sel } from '../lib/state.svelte';
  import Icon from './ui/Icon.svelte';
  const op = $derived(data.content?.operations.find((o) => o.id === sel.op) ?? null);
  const tex = (t: string, display = false) => katex.renderToString(t, { throwOnError: false, displayMode: display });
  const tier = $derived(op ? data.content!.evidence[op.tier] : null);
  // Open/closed per section; stays as the reader left it across operations.
  let open = $state({ io: false, deep: false });
</script>

{#snippet disclosure(id: 'io' | 'deep', title: string, body: import('svelte').Snippet)}
  <section class="acc" class:open={open[id]}>
    <button class="head" aria-expanded={open[id]} aria-controls="acc-{id}" onclick={() => (open[id] = !open[id])}>
      <span>{title}</span><span class="chev"><Icon name="chevron-down" /></span>
    </button>
    <div class="wrap" id="acc-{id}" inert={!open[id]}><div class="inner">{@render body()}</div></div>
  </section>
{/snippet}

<aside class="panel">
  {#if !op}
    <h2>Follow one token through a real model</h2>
    <p class="body">The row of tokens is the exact input the model received, and the line on top is one decoder layer of that run. Every step shows what happened to the one token you pick, using only numbers the model computed.</p>
    <div class="card">
      <h3>How to read this figure</h3>
      <ol class="steps">
        <li><span class="badge">1</span><span>Click a token to follow it.</span></li>
        <li><span class="badge">2</span><span>Click a step on the line, or press <kbd>←</kbd> <kbd>→</kbd>, to open it.</span></li>
        <li><span class="badge">3</span><span>Press <kbd>I</kbd> to see the stored numbers.</span></li>
      </ol>
    </div>
    <p class="muted">Playback speed is set for reading. It is not GPU timing.</p>
  {:else}
    {#key op.id}
      <div class="enter">
        {#if tier}
          <span class="tag" class:conceptual={op.tier === 'conceptual'}>{op.tier === 'conceptual' && op.id === 'weighted' ? 'Observed inputs, conceptual result' : tier.label}</span>
        {/if}
        <h2>{op.title}</h2>
        <p class="body does">{op.does}</p>
        <div class="card math">{@html tex(op.tex, true)}</div>
        <table class="vars"><tbody>
          {#each op.vars as [sym, meaning]}
            <tr><td>{@html tex(sym)}</td><td>{meaning}</td></tr>
          {/each}
        </tbody></table>
        {#snippet io()}
          <dl>
            <dt>In</dt><dd>{op.enters}</dd>
            <dt>Out</dt><dd>{op.leaves}</dd>
            <dt>Why</dt><dd>{op.why}</dd>
            <dt>Next</dt><dd>{op.next}</dd>
          </dl>
        {/snippet}
        {#snippet deep()}<p>{op.deeper}</p>{/snippet}
        <div class="accs">
          {@render disclosure('io', 'In, out and why', io)}
          {@render disclosure('deep', 'The detail behind this step', deep)}
        </div>
        {#if tier}<p class="tierText">{tier.text}</p>{/if}
      </div>
    {/key}
  {/if}
</aside>

<style>
  .panel { padding: 24px; overflow-y: auto; border-left: 1px solid var(--line-1); background: var(--card);
           font: 400 var(--fs-14)/1.43 var(--sans); color: var(--fg-2); }
  h2 { font: 600 var(--fs-24)/1.2 var(--sans); letter-spacing: -0.02em; color: var(--fg-1); margin: 0 0 8px; }
  h3 { font: 600 var(--fs-14)/1.4 var(--sans); color: var(--fg-1); margin: 0 0 12px; }
  p { margin: 0 0 16px; }
  .body { font-size: var(--fs-16); line-height: 1.4; color: var(--fg-2); }
  .does { color: var(--fg-1); }
  .muted { color: var(--fg-3); font-size: var(--fs-12); margin-top: 16px; }

  .card { background: var(--paper); border: 1px solid var(--line-1); border-radius: var(--r-card); padding: 16px; }
  .steps { list-style: none; margin: 0; padding: 0; display: grid; gap: 12px; }
  .steps li { display: flex; align-items: flex-start; gap: 12px; color: var(--fg-1); }
  .badge { flex: none; display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: var(--r-full);
           background: var(--sds-color-background-brand-default); color: var(--sds-color-text-brand-on-brand);
           font: 600 var(--fs-12)/1 var(--mono); }
  .steps li > span:last-child { padding-top: 2px; }

  .enter { animation: enter var(--dur-slow) var(--ease); }
  @keyframes enter { from { opacity: 0; transform: translateY(4px); } }

  .tag { display: inline-block; margin-bottom: 12px; padding: 4px 8px; border-radius: var(--r-control);
         background: var(--sds-color-background-positive-tertiary); color: var(--sds-color-text-positive-default);
         font: 600 var(--fs-12)/1 var(--sans); }
  .tag.conceptual { background: var(--bg-2); color: var(--fg-2); outline: 1px dashed var(--line-2); outline-offset: -1px; }
  .tierText { margin: 16px 0 0; font-size: var(--fs-12); color: var(--fg-3); }

  .math { margin: 16px 0; color: var(--fg-1); overflow-x: auto; overflow-y: hidden; padding: 8px 16px; }
  .vars { border-collapse: collapse; font-size: var(--fs-14); margin-bottom: 20px; }
  .vars td { padding: 4px 12px 4px 0; vertical-align: top; }
  .vars td:first-child { color: var(--fg-1); white-space: nowrap; }

  .accs { border: 1px solid var(--line-1); border-radius: var(--r-card); overflow: hidden; }
  .acc + .acc { border-top: 1px solid var(--line-1); }
  .head { all: unset; box-sizing: border-box; width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 8px;
          padding: 12px 16px; cursor: pointer; font: 600 var(--fs-14)/1.4 var(--sans); color: var(--fg-1);
          transition: background-color var(--dur-fast) var(--ease); }
  .head:hover { background: var(--sds-color-background-default-default-hover); }
  .head:focus-visible { box-shadow: inset var(--focus-ring); }
  .chev { display: inline-flex; color: var(--fg-3); transition: transform var(--dur-slow) var(--ease); }
  .open .chev { transform: rotate(180deg); }
  .wrap { display: grid; grid-template-rows: 0fr; opacity: 0;
          transition: grid-template-rows var(--dur-slow) var(--ease), opacity var(--dur-slow) var(--ease); }
  .open .wrap { grid-template-rows: 1fr; opacity: 1; }
  .inner { overflow: hidden; min-height: 0; }
  .inner > :global(*) { margin: 0 16px 16px; }
  dl { display: grid; grid-template-columns: 40px 1fr; gap: 8px 12px; }
  dt { font: 600 var(--fs-12)/1.6 var(--sans); color: var(--fg-3); }
  dd { margin: 0; }
</style>
