<script lang="ts">
  // The actual model input, one chip per position. Repeated tokens are distinct chips
  // because they are distinct positions. The first generated token is the destination.
  import { data, sel, visible } from '../lib/state.svelte';
  const s = $derived(data.summary!);
  const T = $derived(s.dims.prompt_len);
  function pick(i: number) { sel.phase = 'prefill'; sel.pos = i; sel.key = null; }
  function pickGenerated() { sel.phase = 'generated'; sel.pos = 0; sel.key = null; }
  const gen = $derived(s.generated_tokens[0]);
  function onKeys(e: KeyboardEvent, i: number) {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); i < T ? pick(i) : pickGenerated(); }
  }
</script>

<div class="strip">
  <div class="chips" role="listbox" aria-label="Prompt tokens">
    {#each s.prompt_tokens as t, i}
      {@const selected = sel.phase === 'prefill' && sel.pos === i}
      <button class="chip {t.role}" class:sel={selected} class:key={sel.key === i || sel.hoverKey === i}
              title="position {i} · id {t.id} · {t.role}{JSON.stringify(t.text)}" role="option" aria-selected={selected}
              onclick={() => pick(i)} onkeydown={(e) => onKeys(e, i)}>
        <span class="txt">{visible(t.text)}</span>
        <span class="meta">{i}<i>·</i>{t.id}</span>
      </button>
    {/each}
    <span class="arrow" title="Everything to the left produces the next token">→</span>
    <button class="chip generated" class:sel={sel.phase === 'generated'} class:key={sel.key === T || sel.hoverKey === T}
            title="first generated token · id {gen.id} · its own forward pass (query length 1, keys 0..{T})"
            onclick={pickGenerated}>
      <span class="txt">{visible(gen.text)}</span>
      <span class="meta">{T}<i>·</i>{gen.id}</span>
    </button>
  </div>
  <div class="side">
    {#if sel.phase === 'prefill' && sel.pos !== T - 1}
      <button class="jump" onclick={() => pick(T - 1)}>position {T - 1} chose “{visible(gen.text)}” ↩</button>
    {:else if sel.phase === 'prefill'}
      <span class="hint">position {T - 1}'s final vector chose “{visible(gen.text)}”</span>
    {:else}
      <span class="hint">first generated token's own pass · reads keys 0–{T}</span>
    {/if}
  </div>
</div>

<style>
  .strip { display: flex; align-items: center; gap: 12px; padding: 8px 16px; border-bottom: 1px solid var(--line-1); min-width: 0; }
  .chips { display: flex; flex-wrap: wrap; align-items: stretch; gap: 3px; min-width: 0; flex: 1; }
  .chip { all: unset; cursor: pointer; display: flex; flex-direction: column; align-items: center; gap: 1px; padding: 3px 6px 2px; border-radius: 4px;
          border: 1px solid var(--line-1); background: var(--bg-1); flex: none; }
  .chip:focus-visible { outline: 2px solid var(--sel); outline-offset: 1px; }
  .txt { font: 12px var(--mono); color: var(--fg-1); white-space: pre; }
  .meta { font: 10px var(--mono); color: var(--fg-3); font-variant-numeric: tabular-nums; }
  .meta i { font-style: normal; margin: 0 2px; opacity: 0.6; }
  .special .txt, .template .txt { color: var(--fg-3); }
  .special { border-style: dashed; }
  .user { border-color: var(--line-2); }
  .chip:hover { border-color: var(--fg-3); }
  .chip.key { background: var(--pin-bg); }
  .chip.sel { border-color: var(--sel); box-shadow: inset 0 -2px var(--sel); }
  .chip.sel .txt { color: var(--fg-1); }
  .generated { border-color: var(--gen); }
  .generated .txt { color: var(--gen); }
  .arrow { align-self: center; color: var(--fg-3); padding: 0 4px; }
  .side { flex: none; }
  .jump { all: unset; cursor: pointer; font: 12px var(--sans); color: var(--fg-2); border: 1px solid var(--line-2); padding: 4px 9px; border-radius: 4px; }
  .jump:hover { color: var(--fg-1); border-color: var(--fg-3); }
  .hint { font: 12px var(--sans); color: var(--fg-3); }
</style>
