<script lang="ts">
  import { onMount } from 'svelte';
  import { getContent, getRuns, getSummary, type RunInfo } from './lib/api';
  import { data, readout, sel, ui } from './lib/state.svelte';
  import { ORDER } from './lib/layout';
  import { gqaGroup, kvHeadFor } from './lib/math';
  import TokenStrip from './components/TokenStrip.svelte';
  import Diagram from './components/Diagram.svelte';
  import Explanation from './components/Explanation.svelte';

  let runs = $state<RunInfo[]>([]);
  const s = $derived(data.summary);
  const ops = $derived(data.content?.operations ?? []);

  onMount(async () => {
    try {
      [runs, data.content] = await Promise.all([getRuns(), getContent()]);
      const fromHash = location.hash.slice(1);
      const pick = runs.find((r) => r.key === fromHash) ?? runs.find((r) => /cat/.test(r.prompt)) ?? runs[0];
      if (pick) await openRun(pick.key);
      else data.error = 'No saved runs found. Capture one with capture_fixture.py or the desktop app.';
    } catch (e) { data.error = String((e as Error).message ?? e); }
  });

  async function openRun(key: string) {
    data.error = '';
    try {
      const summary = await getSummary(key);
      Object.assign(sel, { run: key, phase: 'prefill', pos: summary.dims.prompt_len - 1, layer: 0, head: 0, key: null, hoverKey: null });
      data.summary = summary;
      history.replaceState(null, '', `#${key}`);
    } catch (e) { data.error = String((e as Error).message ?? e); }
  }

  $effect(() => {
    document.documentElement.dataset.theme = ui.theme;
    document.documentElement.dataset.motion = ui.motion ? 'on' : 'off';
  });
  onMount(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) ui.motion = false;
  });

  $effect(() => { void sel.op; void sel.level; void sel.run; readout.current = null; });

  function step(d: number) {
    const k = sel.op ? ORDER.indexOf(sel.op as never) : -1;
    const n = Math.max(0, Math.min(ORDER.length - 1, k + d));
    sel.op = ORDER[n];
    if (sel.level === 'overview') sel.level = 'focus';
  }
  function setLayer(l: number) { if (s) sel.layer = Math.max(0, Math.min(s.dims.layers - 1, l)); }
  function setHead(h: number) { if (s) sel.head = (h + s.dims.heads) % s.dims.heads; }

  function keys(e: KeyboardEvent) {
    if ((e.target as Element | null)?.closest?.('input, select, textarea')) return;
    const map: Record<string, () => void> = {
      ArrowRight: () => step(1), ArrowLeft: () => step(-1),
      ArrowUp: () => setLayer(sel.layer + 1), ArrowDown: () => setLayer(sel.layer - 1),
      ']': () => setHead(sel.head + 1), '[': () => setHead(sel.head - 1),
      i: () => { if (sel.op) sel.level = sel.level === 'inspect' ? 'focus' : 'inspect'; },
      Escape: () => {
        if (readout.pinned || sel.key != null) { sel.key = null; readout.pinned = null; }
        else if (sel.level === 'inspect') sel.level = 'focus';
        else { sel.op = null; sel.level = 'overview'; }
      },
      ' ': () => (ui.playing = !ui.playing),
    };
    if (map[e.key]) { e.preventDefault(); map[e.key](); }
  }
  const v = $derived(s?.verification ?? {});
  const verified = $derived(v.logits_match_stock_eager === true && v.faithful_to_upstream_eager === true);
</script>

<svelte:window onkeydown={keys} />

<div class="app">
  <header class="top">
    <span class="brand">TensorScope</span>
    <select aria-label="Saved run" value={sel.run} onchange={(e) => openRun((e.target as HTMLSelectElement).value)}>
      {#each runs as r}
        <option value={r.key}>#{r.id} {r.db === 'tensorscope_runs.sqlite3' ? '' : `(${r.db.replace('.sqlite3', '')}) `}“{r.prompt.slice(0, 40)}”</option>
      {/each}
    </select>
    {#if s}
      <span class="model">{v.model} · {s.dims.layers} layers · d {s.dims.hidden} · {s.dims.heads} heads / {s.dims.kv_heads} kv · {v.weight_dtype}</span>
      <span class="ver" class:ok={verified} title="Prefill logits re-run under stock eager attention: max |Δ| = {v.logits_max_abs_diff_vs_stock_eager}. Attention implementation compared with upstream eager on {v.attention_calls_verified} captured calls. The generated-token pass is covered by the attention comparison, not by the logits re-run.">
        {verified ? `verified: prefill logits identical to stock eager · ${v.attention_calls_verified} attention calls match upstream` : 'not verified'}
      </span>
    {/if}
    <span class="spacer"></span>
    <button class="ghost" onclick={() => (ui.theme = ui.theme === 'dark' ? 'light' : 'dark')}>{ui.theme === 'dark' ? 'Light' : 'Dark'}</button>
  </header>

  {#if data.error}
    <p class="error">{data.error}</p>
  {/if}

  {#if s && data.content}
    <TokenStrip />
    <div class="work">
      <section class="center">
        <div class="controls">
          <div class="rail" role="tablist" aria-label="Operations">
            <button class="nav" aria-label="previous operation" onclick={() => step(-1)}>‹</button>
            {#each ORDER as id}
              {@const o = ops.find((x) => x.id === id)}
              <button role="tab" aria-selected={sel.op === id} class:on={sel.op === id}
                onclick={() => { sel.op = id; if (sel.level === 'overview') sel.level = 'focus'; }}>{o?.label}</button>
            {/each}
            <button class="nav" aria-label="next operation" onclick={() => step(1)}>›</button>
          </div>
          <div class="pickers">
            <label>layer
              <button class="nav" onclick={() => setLayer(sel.layer - 1)} aria-label="previous layer">‹</button>
              <input type="range" min="0" max={s.dims.layers - 1} value={sel.layer} oninput={(e) => setLayer(+(e.target as HTMLInputElement).value)} />
              <b>{sel.layer}</b>
              <button class="nav" onclick={() => setLayer(sel.layer + 1)} aria-label="next layer">›</button>
            </label>
            <label>head
              <button class="nav" onclick={() => setHead(sel.head - 1)} aria-label="previous head">‹</button>
              <select value={sel.head} onchange={(e) => setHead(+(e.target as HTMLSelectElement).value)}>
                {#each Array(s.dims.heads) as _, h}<option value={h}>h{h} · kv{kvHeadFor(h, s.dims.heads, s.dims.kv_heads)}</option>{/each}
              </select>
              <button class="nav" onclick={() => setHead(sel.head + 1)} aria-label="next head">›</button>
            </label>
            <span class="play">
              <button onclick={() => (ui.playing = !ui.playing)}>{ui.playing ? 'Pause' : 'Play'}</button>
              <select aria-label="Playback speed" bind:value={ui.speed}>
                <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
              </select>
              <label class="chk"><input type="checkbox" bind:checked={ui.motion} /> motion</label>
            </span>
          </div>
        </div>
        <div class="canvas"><Diagram /></div>
        <footer class="readout" aria-live="polite">
          {#if readout.current}
            <span class="where">{readout.current.where}</span>
            <span class="val">{readout.current.value}</span>
            {#if readout.current.note}<span class="note">{readout.current.note}</span>{/if}
          {:else}
            <span class="where">{sel.phase === 'prefill' ? 'prompt prefill' : 'first generated token pass'} · position {sel.phase === 'prefill' ? sel.pos : s.dims.prompt_len} · layer {sel.layer} · head {sel.head} (kv {kvHeadFor(sel.head, s.dims.heads, s.dims.kv_heads)}, group of {gqaGroup(s.dims.heads, s.dims.kv_heads)}){sel.key != null ? ` · pinned key ${sel.key}` : ''}</span>
            <span class="note">hover any cell for its exact stored value · ← → operation · ↑ ↓ layer · [ ] head · I inspect · Esc back</span>
          {/if}
        </footer>
      </section>
      <Explanation />
    </div>
  {:else if !data.error}
    <p class="loading">Loading run — the first request reads the model's structure from the local Hugging Face cache.</p>
  {/if}
</div>

<style>
  .app { height: 100vh; display: flex; flex-direction: column; }
  .top { display: flex; align-items: center; gap: 16px; padding: 0 16px; height: 44px; border-bottom: 1px solid var(--line-1); flex: none; min-width: 0; }
  .brand { font: 600 14px var(--sans); color: var(--fg-1); letter-spacing: 0.01em; }
  .top select { max-width: 280px; }
  .model { font: 12px var(--mono); color: var(--fg-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .ver { font: 12px var(--sans); color: var(--warn); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; cursor: help; }
  .ver.ok { color: var(--ok); }
  .spacer { flex: 1; }
  .loading { margin: 24px 16px; color: var(--fg-3); font: 13px var(--sans); }
  .error { margin: 12px 16px; color: var(--warn); font: 13px var(--sans); }
  .work { flex: 1; display: grid; grid-template-columns: 1fr 330px; min-height: 0; }
  .center { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px 16px; padding: 6px 12px; border-bottom: 1px solid var(--line-1); }
  .rail { display: flex; align-items: center; gap: 1px; flex-wrap: wrap; }
  .rail button { all: unset; cursor: pointer; font: 12px var(--sans); color: var(--fg-3); padding: 3px 7px; border-radius: 3px; }
  .rail button:hover { color: var(--fg-1); }
  .rail button.on { color: var(--fg-1); background: var(--bg-2); }
  .pickers { display: flex; align-items: center; gap: 16px; }
  .pickers label { display: flex; align-items: center; gap: 4px; font: 12px var(--sans); color: var(--fg-3); }
  .pickers b { font: 600 12px var(--mono); color: var(--fg-1); min-width: 18px; text-align: right; font-variant-numeric: tabular-nums; }
  .pickers input[type='range'] { width: 110px; accent-color: var(--sel); }
  .nav { all: unset; cursor: pointer; color: var(--fg-2); padding: 0 4px; font-size: 15px; line-height: 1; }
  .nav:hover { color: var(--fg-1); }
  .play { display: flex; align-items: center; gap: 6px; }
  .play > button { all: unset; cursor: pointer; font: 12px var(--sans); color: var(--fg-1); border: 1px solid var(--line-2); border-radius: 4px; padding: 2px 10px; }
  .chk { gap: 4px; }
  .canvas { flex: 1; min-height: 0; padding: 6px; }
  .readout { display: flex; align-items: baseline; gap: 14px; padding: 6px 14px; border-top: 1px solid var(--line-1); min-height: 30px; box-sizing: border-box; font: 12px var(--mono); overflow: hidden; white-space: nowrap; }
  .where { color: var(--fg-2); overflow: hidden; text-overflow: ellipsis; }
  .val { color: var(--fg-1); font-weight: 600; font-variant-numeric: tabular-nums; }
  .note { color: var(--fg-3); font-family: var(--sans); overflow: hidden; text-overflow: ellipsis; }
  .ghost { all: unset; cursor: pointer; font: 12px var(--sans); color: var(--fg-2); }
  .ghost:hover { color: var(--fg-1); }
</style>
