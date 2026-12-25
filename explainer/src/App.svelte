<script lang="ts">
  import { onMount } from 'svelte';
  import { getContent, getRuns, getSummary, type RunInfo } from './lib/api';
  import { data, readout, sel, ui } from './lib/state.svelte';
  import { ORDER } from './lib/layout';
  import { gqaGroup, kvHeadFor } from './lib/math';
  import LayerMap from './components/LayerMap.svelte';
  import Stage from './components/Stage.svelte';
  import Dock from './components/Dock.svelte';
  import Explanation from './components/Explanation.svelte';
  import Icon from './components/ui/Icon.svelte';
  import IconButton from './components/ui/IconButton.svelte';
  import Select from './components/ui/Select.svelte';
  import Tabs from './components/ui/Tabs.svelte';
  import Popover from './components/ui/Popover.svelte';
  import Landing from './components/Landing.svelte';

  let runs = $state<RunInfo[]>([]);
  const s = $derived(data.summary);
  const ops = $derived(data.content?.operations ?? []);
  const opLabel = $derived(sel.op ? (ops.find((x) => x.id === sel.op)?.label ?? sel.op) : 'Overview');

  // ?theme=light|dark (aliases paper|night), read once before first paint.
  const qt = new URLSearchParams(location.search).get('theme');
  if (qt === 'light' || qt === 'paper') ui.theme = 'light';
  else if (qt === 'dark' || qt === 'night') ui.theme = 'dark';

  // Prompt up to ~60 chars, cut at a word boundary.
  function clip(p: string) {
    if (p.length <= 60) return p;
    const c = p.slice(0, 60), sp = c.lastIndexOf(' ');
    return (sp > 30 ? c.slice(0, sp) : c).trimEnd() + '…';
  }

  let verOpen = $state(false);
  let helpOpen = $state(false);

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
      history.replaceState(null, '', `${location.search}#${key}`);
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
  }
  // Play: one step at a time, then the next layer (the embedding only happens once), then stop.
  $effect(() => {
    if (!ui.playing || !s) return;
    if (!sel.op) { step(1); return; }
    const last = sel.op === ORDER[ORDER.length - 1], end = sel.layer >= s.dims.layers - 1;
    const t = setTimeout(() => {
      if (!last) step(1);
      else if (end) ui.playing = false;
      else { sel.layer += 1; sel.op = 'norm'; }
    }, 2600 / ui.speed);
    return () => clearTimeout(t);
  });
  function setLayer(l: number) { if (s) sel.layer = Math.max(0, Math.min(s.dims.layers - 1, l)); }
  function setHead(h: number) { if (s) sel.head = (h + s.dims.heads) % s.dims.heads; }

  function keys(e: KeyboardEvent) {
    if ((e.target as Element | null)?.closest?.('input, select, textarea')) return;
    if (e.key === ' ' && (e.target as Element | null)?.closest?.('button')) return; // Space presses the focused button
    const map: Record<string, () => void> = {
      ArrowRight: () => step(1), ArrowLeft: () => step(-1),
      ArrowUp: () => setLayer(sel.layer + 1), ArrowDown: () => setLayer(sel.layer - 1),
      ']': () => setHead(sel.head + 1), '[': () => setHead(sel.head - 1),
      i: () => { if (sel.op) sel.level = sel.level === 'inspect' ? 'overview' : 'inspect'; },
      '?': () => (helpOpen = !helpOpen),
      Escape: () => {
        if (helpOpen || verOpen) { helpOpen = false; verOpen = false; }
        else if (readout.pinned || sel.key != null) { sel.key = null; readout.pinned = null; }
        else if (sel.level === 'inspect') sel.level = 'overview';
        else { sel.op = null; sel.level = 'overview'; }
      },
      ' ': () => (ui.playing = !ui.playing),
    };
    if (map[e.key]) { e.preventDefault(); map[e.key](); }
  }
  const v = $derived(s?.verification ?? {});
  const verified = $derived(v.logits_match_stock_eager === true && v.faithful_to_upstream_eager === true);
  const KEYS: [string[], string][] = [
    [['←', '→'], 'previous / next step'], [['↑', '↓'], 'layer'], [['[', ']'], 'head'],
    [['I'], 'inspect'], [['Space'], 'play / pause'], [['Esc'], 'back'], [['?'], 'this help'],
  ];
</script>


<svelte:window onkeydown={keys} />

<div class="app">
  {#if ui.intro}<Landing />{/if}
  <header class="top">
    <span class="brand"><Icon name="layers" size={20} />TensorScope</span>
    <Select class="run" aria-label="Saved run" value={sel.run} onchange={(e) => openRun((e.target as HTMLSelectElement).value)}>
      {#each runs as r}
        <option value={r.key} title="db: {r.db}">#{r.id} “{clip(r.prompt)}”</option>
      {/each}
    </Select>
    {#if s}
      <Popover id="ver-pop" bind:open={verOpen} hover>
        {#snippet trigger()}
          <button type="button" class="ver" class:ok={verified} aria-expanded={verOpen} aria-controls="ver-pop" onclick={() => (verOpen = !verOpen)}>
            <Icon name={verified ? 'check-circle' : 'x'} />{verified ? 'Verified' : 'Not verified'}
          </button>
        {/snippet}
        <dl class="kv">
          <dt>model</dt><dd>{v.model}</dd>
          <dt>layers</dt><dd>{s.dims.layers}</dd>
          <dt>hidden d</dt><dd>{s.dims.hidden}</dd>
          <dt>heads / kv heads</dt><dd>{s.dims.heads} / {s.dims.kv_heads}</dd>
          <dt>head_dim</dt><dd>{s.dims.head_dim}</dd>
          <dt>dtype</dt><dd>{String(v.weight_dtype).replace('torch.', '')}</dd>
          <dt>logits max |Δ| vs stock eager</dt><dd>{v.logits_max_abs_diff_vs_stock_eager}</dd>
          <dt>attention calls verified</dt><dd>{v.attention_calls_verified}</dd>
        </dl>
      </Popover>
    {/if}
    <span class="spacer"></span>
    <Tabs label="Theme" bind:value={ui.theme} items={[{ value: 'light', label: 'Light', icon: 'sun' }, { value: 'dark', label: 'Dark', icon: 'moon' }]} />
  </header>

  {#if data.error}
    <p class="error">{data.error}</p>
  {/if}

  {#if s && data.content}
    <LayerMap />
    <div class="work">
      <section class="center">
        <div class="canvas"><Stage /><Dock {opLabel} {step} {setHead} /></div>
        <footer class="readout" aria-live="polite">
          {#if readout.current}
            <span class="where">{readout.current.where}</span>
            <span class="val">{readout.current.value}</span>
            {#if readout.current.note}<span class="note">{readout.current.note}</span>{/if}
          {:else}
            <span class="idle">{sel.phase === 'prefill' ? 'prefill' : 'generated pass'} · position {sel.phase === 'prefill' ? sel.pos : s.dims.prompt_len} · layer {sel.layer} · head {sel.head} (kv {kvHeadFor(sel.head, s.dims.heads, s.dims.kv_heads)}, group of {gqaGroup(s.dims.heads, s.dims.kv_heads)}){sel.key != null ? ` · pinned key ${sel.key}` : ''}</span>
          {/if}
          <span class="spacer"></span>
          <Popover id="help-pop" bind:open={helpOpen} placement="top-end">
            {#snippet trigger()}
              <IconButton icon="help-circle" label="Keyboard shortcuts" tip="top" aria-expanded={helpOpen} aria-controls="help-pop" onclick={() => (helpOpen = !helpOpen)} />
            {/snippet}
            <dl class="kv keys">
              {#each KEYS as [ks, what]}<dt>{#each ks as k}<kbd>{k}</kbd>{/each}</dt><dd>{what}</dd>{/each}
            </dl>
          </Popover>
        </footer>
      </section>
      <Explanation />
    </div>
  {:else if !data.error}
    <p class="loading">Loading run. The first request reads the model's structure from the local Hugging Face cache.</p>
  {/if}
</div>

<style>
  .app { height: 100vh; display: flex; flex-direction: column; background: var(--paper); }
  .top { display: flex; align-items: center; gap: 16px; padding: 0 24px; height: 56px; flex: none; min-width: 0;
    background: var(--card); box-shadow: inset 0 -1px 0 var(--line-1); }
  .brand { display: inline-flex; align-items: center; gap: 8px; font: 600 var(--fs-16)/1 var(--sans); letter-spacing: -0.01em; color: var(--ink); flex: none; }
  .top :global(.run) { max-width: 360px; }
  .spacer { flex: 1; }

  .ver { display: inline-flex; align-items: center; gap: 4px; height: 32px; padding: 0 8px; margin: 0; border: 0; cursor: pointer;
    border-radius: var(--r-control); background: transparent; font: var(--sds-font-body-small-strong); color: var(--warn);
    transition: background-color var(--dur-fast) var(--ease); }
  .ver.ok { color: var(--ok); }
  .ver:hover, .ver[aria-expanded='true'] { background: var(--hover); }
  .kv { margin: 0; display: grid; grid-template-columns: auto auto; gap: 8px 24px; white-space: nowrap; font: var(--sds-font-body-small); }
  .kv dt { color: var(--fg-3); }
  .kv dd { margin: 0; font-family: var(--mono); text-align: right; font-variant-numeric: tabular-nums; }
  .keys dt { display: flex; gap: 4px; }
  .keys dd { font-family: var(--sans); text-align: left; color: var(--fg-2); }

  .loading { margin: 24px; color: var(--fg-3); }
  .error { margin: 12px 24px; color: var(--warn); }
  .work { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) clamp(320px, 26vw, 360px); min-height: 0; }
  .center { display: flex; flex-direction: column; min-width: 0; min-height: 0; }

  /* the dock floats in the bottom padding, so it never covers the tokens */
  .canvas { position: relative; flex: 1; min-height: 0; padding: 8px 8px 88px; }
  .readout { display: flex; align-items: center; gap: 16px; padding: 0 12px 0 24px; height: 44px; flex: none;
    background: var(--card); box-shadow: inset 0 1px 0 var(--line-1); font: var(--fs-12) var(--mono); white-space: nowrap; }
  .where { color: var(--fg-2); flex: none; }
  .val { color: var(--ink); font-weight: 500; font-variant-numeric: tabular-nums; }
  .note { color: var(--fg-3); font-family: var(--sans); overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .idle { color: var(--fg-3); overflow: hidden; text-overflow: ellipsis; min-width: 0; }
</style>
