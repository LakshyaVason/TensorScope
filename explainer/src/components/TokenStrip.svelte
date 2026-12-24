<script lang="ts">
  // The actual model input, one chip per position. Repeated tokens are distinct chips
  // because they are distinct positions. The first generated token is the destination.
  import { data, sel, ui, visible } from '../lib/state.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { spec } from '../lib/view';
  import { f32 } from '../lib/math';
  import { sequential } from '../lib/color';
  import Icon from './ui/Icon.svelte';
  const s = $derived(data.summary!);
  const T = $derived(s.dims.prompt_len);
  function pick(i: number) { sel.phase = 'prefill'; sel.pos = i; sel.key = null; }
  function pickGenerated() { sel.phase = 'generated'; sel.pos = 0; sel.key = null; }
  const gen = $derived(s.generated_tokens[0]);
  function onKeys(e: KeyboardEvent, i: number) {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); i < T ? pick(i) : pickGenerated(); }
  }
  // Text can be missing from the stored run; then the real token id is shown instead of a bare "?".
  const label = (t: { id: number; text: string | null }) => (t.text == null ? `#${t.id}` : visible(t.text));

  // Captured softmax row of the selected query, keyed by absolute position (keys 0..len-1).
  const attnOp = $derived(sel.op === 'softmax' || sel.op === 'scores');
  const wt = useSlice(() => (attnOp ? spec('attention_weights', `0,${sel.head},${sel.pos},:`) : null));
  const w = (i: number) => (attnOp && wt.value && i < wt.value.data.length ? wt.value.data[i] : null);
  const barColor = $derived(sequential(ui.theme, 1));

  let chips: HTMLDivElement;
  let fadeL = $state(false), fadeR = $state(false);
  function edges() {
    if (!chips) return;
    fadeL = chips.scrollLeft > 1;
    fadeR = chips.scrollLeft + chips.clientWidth < chips.scrollWidth - 1;
  }
  $effect(() => {
    const i = sel.phase === 'generated' ? T : sel.pos;
    chips?.querySelector(`[data-pos="${i}"]`)?.scrollIntoView({ inline: 'nearest', block: 'nearest' });
    edges();
  });
  $effect(() => {
    const ro = new ResizeObserver(edges);
    ro.observe(chips);
    return () => ro.disconnect();
  });
</script>

{#snippet bar(i: number)}
  {@const v = w(i)}
  <span class="bar" class:on={v != null} style="--w:{v ?? 0}; background:{barColor}" aria-hidden="true"></span>
{/snippet}

<div class="strip">
  <div class="chips" class:fadeL class:fadeR role="listbox" aria-label="Prompt tokens" bind:this={chips} onscroll={edges}>
    {#each s.prompt_tokens as t, i}
      {@const selected = sel.phase === 'prefill' && sel.pos === i}
      {@const v = w(i)}
      <button class="chip {t.role}" class:sel={selected} class:key={sel.key === i} class:hk={sel.hoverKey === i} class:noText={t.text == null}
              data-pos={i}
              title="position {i} · id {t.id} · {t.role}{t.text == null ? ' · text not stored' : ' ' + JSON.stringify(t.text)}{v != null ? ` · weight ${f32(v)}` : ''}"
              role="option" aria-selected={selected}
              onclick={() => pick(i)} onkeydown={(e) => onKeys(e, i)}>
        <span class="txt">{label(t)}</span>
        <span class="meta">{i}</span>
        {@render bar(i)}
      </button>
    {/each}
    <span class="arrow" title="Everything to the left produces the next token"><Icon name="arrow-right" /></span>
    {#if gen}
      {@const v = w(T)}
      <button class="chip generated" class:sel={sel.phase === 'generated'} class:key={sel.key === T} class:hk={sel.hoverKey === T}
              class:noText={gen.text == null} data-pos={T}
              title="first generated token · id {gen.id} · its own forward pass (query length 1, keys 0..{T}){v != null ? ` · weight ${f32(v)}` : ''}"
              onclick={pickGenerated}>
        <span class="txt">{label(gen)}</span>
        <span class="meta">{T}</span>
        {@render bar(T)}
      </button>
    {/if}
  </div>
</div>

<style>
  .strip { display: flex; align-items: center; height: 48px; box-sizing: border-box; padding: 0 12px;
           border-bottom: 1px solid var(--line-1); background: var(--card); min-width: 0; }
  .chips { scroll-padding-inline: 48px; display: flex; flex-wrap: nowrap; align-items: center; gap: 4px; min-width: 0; flex: 1;
           overflow-x: auto; overflow-y: hidden; padding: 6px 4px; scrollbar-width: none; }
  .chips::-webkit-scrollbar { display: none; }
  /* edge fades only where there is more to scroll to */
  .chips.fadeL { -webkit-mask-image: linear-gradient(90deg, transparent, #000 32px); mask-image: linear-gradient(90deg, transparent, #000 32px); }
  .chips.fadeR { -webkit-mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent); mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent); }
  .chips.fadeL.fadeR { -webkit-mask-image: linear-gradient(90deg, transparent, #000 32px, #000 calc(100% - 32px), transparent);
                       mask-image: linear-gradient(90deg, transparent, #000 32px, #000 calc(100% - 32px), transparent); }

  .chip { all: unset; position: relative; box-sizing: border-box; cursor: pointer; flex: none; display: inline-flex; align-items: center; gap: 4px;
          height: 32px; padding: 0 12px; border-radius: var(--r-control); overflow: hidden;
          border: 1px solid var(--sds-color-border-default-secondary); background: var(--card);
          transition: transform var(--dur-fast) var(--ease), background-color var(--dur-fast) var(--ease),
                      border-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); }
  .chip:hover, .chip.hk { transform: var(--lift); background: var(--sds-color-background-default-default-hover); border-color: var(--line-2); box-shadow: var(--shadow-1); }
  .chip:hover .txt { text-decoration: underline; text-underline-offset: 3px; text-decoration-thickness: 1px; }
  .chip:active { transform: scale(.98); box-shadow: none; transition-duration: 0ms; }
  .chip:focus-visible { outline: none; box-shadow: var(--focus-ring); }
  .chip.hk { border-color: var(--fg-2); }

  .txt { font: 400 var(--fs-14)/1 var(--sans); color: var(--ink); white-space: pre; }
  .meta { display: none; font: var(--fs-11)/1 var(--mono); color: var(--fg-3); font-variant-numeric: tabular-nums; }
  .chip:hover .meta, .chip.sel .meta, .chip.hk .meta { display: inline; }
  .noText .txt { font: var(--fs-12)/1 var(--mono); color: var(--fg-2); }

  /* Template and special tokens are the chat wrapper, not the user's words: present but quiet. */
  .template, .special { height: 28px; padding: 0 6px; background: transparent; border-color: transparent; }
  .template .txt, .special .txt { font: var(--fs-11)/1 var(--mono); color: var(--fg-3); }

  /* amber = the user's selection only: chosen token and pinned key */
  .chip.key { background: var(--pin-bg); border-color: var(--sel); }
  .chip.sel { border-color: var(--sel); box-shadow: inset 0 -2px var(--sel); }
  .chip.sel:hover { box-shadow: inset 0 -2px var(--sel), var(--shadow-1); }
  .chip.sel .txt { color: var(--ink); font-weight: 600; }

  .generated { border: 1.5px solid var(--gen); }
  .generated .txt { color: var(--gen); font-weight: 600; }
  .generated.sel { border-color: var(--sel); }
  .arrow { flex: none; display: inline-flex; color: var(--fg-3); padding: 0 4px; }

  /* captured attention weight of this key for the selected query */
  .bar { position: absolute; left: 0; right: 0; bottom: 0; height: 3px; transform-origin: left; transform: scaleX(0); opacity: 0;
         transition: transform var(--dur-slow) var(--ease), opacity var(--dur-slow) var(--ease); pointer-events: none; }
  .bar.on { transform: scaleX(var(--w)); opacity: 1; }
  .chip.sel .bar { bottom: 2px; }
</style>
