<script lang="ts">
  // scores / softmax: one query row of one head, then (inspect) the whole matrix.
  import AttentionRow from './AttentionRow.svelte';
  import AttentionMatrix from './AttentionMatrix.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, geometry, queryAbs, readout, sel, ui } from '../lib/state.svelte';
  import { keyLabels, queryLabels, spec } from '../lib/view';
  import { allowed, f32, isMaskedScore, short } from '../lib/math';

  // `bare`: the token row right below already labels the columns
  let { op, level, w, h, bare = false }: { op: 'scores' | 'softmax'; level: string; w: number; h: number; bare?: boolean } = $props();
  const s = $derived(data.summary!);
  const g = $derived(geometry(s, sel.phase));
  const abs = $derived(queryAbs(s));
  const big = $derived(level === 'focus' || level === 'inspect');
  const sc = useSlice(() => spec('attention_scores', `0,${sel.head},${sel.pos},:`));
  const wt = useSlice(() => (op === 'softmax' || big ? spec('attention_weights', `0,${sel.head},${sel.pos},:`) : null));
  const full = useSlice(() => (level === 'inspect' ? spec(op === 'scores' ? 'attention_scores' : 'attention_weights', `0,${sel.head},:,:`) : null));
  const fullOther = useSlice(() => (level === 'inspect' ? spec(op === 'scores' ? 'attention_weights' : 'attention_scores', `0,${sel.head},:,:`) : null));
  const labels = $derived(keyLabels(s));

  // softmax replays the morph from scores each time it is opened or the selection moves
  let mode = $state<'scores' | 'weights'>('scores');
  $effect(() => {
    void sel.head; void sel.pos; void sel.layer;
    if (op === 'scores') { mode = 'scores'; return; }
    mode = ui.motion ? 'scores' : 'weights';
    if (!ui.motion) return;
    const t = setTimeout(() => (mode = 'weights'), 500);
    return () => clearTimeout(t);
  });

  function show(i: number, j: number | null, scoreRow: Float32Array | null, weightRow: Float32Array | null, kj = j) {
    if (j == null || kj == null) { readout.current = null; sel.hoverKey = null; return; }
    sel.hoverKey = j;
    const a = s.dims.prompt_len, absI = i;
    const sv = scoreRow?.[kj], wv = weightRow?.[kj];
    const ok = allowed(j, absI);
    readout.current = {
      where: `${sel.phase} · layer ${sel.layer} · head ${sel.head} · query ${absI} “${labels[absI]}” → key ${j} “${labels[j]}”`,
      value: ok ? `score ${sv == null ? '…' : f32(sv)}   weight ${wv == null ? '…' : f32(wv)}` : `masked${sv != null && isMaskedScore(sv) ? ` (stored score ${f32(sv)})` : ''} · weight ${wv == null ? '…' : f32(wv)}`,
      note: ok ? undefined : 'future position — forbidden, not merely unlikely',
    };
    void a;
  }
  const pinned = $derived(sel.key);
  const scale = $derived(1 / Math.sqrt(s.dims.head_dim));
  const inspect = $derived(level === 'inspect');
  const side = $derived(inspect ? Math.min(h - 30, w * 0.5) : 0);
  const rowW = $derived(inspect ? w - side - 57 : w);
  const rowH = $derived(inspect ? Math.min(h - 170, 320) : h - (bare ? 72 : 128));
  const focusKey = $derived(sel.hoverKey ?? pinned);
  // argmax over the allowed keys of the captured row: picked by TensorScope (derived), value is the model's
  let ph = $state(0);
  const peak = $derived.by(() => {
    const row = op === 'softmax' ? wt.value?.data : sc.value?.data;
    if (!row || row.length !== labels.length) return null;
    let j = -1;
    for (let k = 0; k < row.length; k++) if (allowed(k, abs) && (j < 0 || row[k] > row[j])) j = k;
    return j < 0 ? null : { j, v: row[j] };
  });
</script>

{#if !big}
  <div class="ov">
    <div class="plot" bind:clientHeight={ph}>
    <AttentionRow scores={sc.value?.data ?? null} weights={op === 'softmax' ? (wt.value?.data ?? null) : null} absQ={abs} labels={labels}
      width={w} height={Math.max(10, ph)} mode={op === 'softmax' ? 'weights' : 'scores'} compact pinned={sel.key} peak={peak?.j ?? null}
      hover={sel.hoverKey} onhover={(j) => show(abs, j, sc.value?.data ?? null, wt.value?.data ?? null)} />
    </div>
    {#if peak}
      <p class="peak"><span class="derived" title="largest allowed {op === 'softmax' ? 'weight' : 'score'} in this captured row; the pick is TensorScope's (derived), the value is the model's">max</span> {#key peak.v}<b class="xf">{short(peak.v, 2)}</b>{/key}<br />{#key peak.j}<span class="tk xf">→ {labels[peak.j]}</span>{/key}</p>
    {/if}
  </div>
{:else}
  <div class="attn" class:inspect>
   <div class="left">
    <div class="eq">
      {#if op === 'scores'}
        <span>s<sub>{abs},j</sub> = q̃<sub>{abs}</sub>·k̃<sub>j</sub> × 1/√{s.dims.head_dim} ({f32(Math.fround(scale))}) + mask</span>
      {:else}
        <span>a<sub>{abs},j</sub> = exp(s<sub>{abs},j</sub>) / Σ<sub>j′≤{abs}</sub> exp(s<sub>{abs},j′</sub>)</span>
        <span class="toggle">
          <button class:on={mode === 'scores'} onclick={() => (mode = 'scores')}>scores</button>
          <button class:on={mode === 'weights'} onclick={() => (mode = 'weights')}>weights</button>
        </span>
      {/if}
      {#if focusKey != null && sc.value}
        <span class="inst">j = {focusKey} “{labels[focusKey]}”: {allowed(focusKey, abs) ? (op === 'scores' ? `s = ${f32(sc.value.data[focusKey])}` : `s = ${f32(sc.value.data[focusKey])} → a = ${wt.value ? f32(wt.value.data[focusKey]) : '…'}`) : 'masked'}</span>
      {/if}
    </div>
    <AttentionRow scores={sc.value?.data ?? null} weights={op === 'softmax' ? (wt.value?.data ?? null) : null} absQ={abs} {labels}
      width={rowW} height={rowH} {bare} {mode} {pinned} hover={sel.hoverKey}
      onhover={(j) => show(abs, j, sc.value?.data ?? null, wt.value?.data ?? null)}
      onpin={(j) => (sel.key = sel.key === j ? null : j)} />
    <p class="legend">
      <span class="sw hatch"></span> masked: key after the query, forbidden by the causal rule
      {#if op === 'softmax'}<span class="sep">·</span> bar height = weight on a 0–1 axis; the allowed weights sum to 1{:else}<span class="sep">·</span> bars from zero; height = score{/if}
    </p>
   </div>
    {#if level === 'inspect'}
      <div class="matrix">
        <p class="mcap">{op === 'scores' ? 'attention_scores' : 'attention_weights'}[0, {sel.head}, :, :] · {g.queryLen} × {g.keyLen} · click a cell to pin</p>
        <AttentionMatrix values={full.value?.data ?? null} queryLen={g.queryLen} keyLen={g.keyLen} mode={op === 'scores' ? 'scores' : 'weights'}
          qLabels={queryLabels(s)} kLabels={labels} size={{ w: side, h: side - 24 }} selRow={sel.pos} pinKey={sel.key}
          onhover={(c) => {
            if (!c) return show(0, null, null, null);
            const absI = c.i + g.keyLen - g.queryLen;
            const S = op === 'scores' ? full.value : fullOther.value, W = op === 'scores' ? fullOther.value : full.value;
            const k = c.i * g.keyLen + c.j;
            sel.hoverKey = c.j;
            readout.current = {
              where: `${sel.phase} · layer ${sel.layer} · head ${sel.head} · [0, ${sel.head}, ${c.i}, ${c.j}] · query ${absI} “${labels[absI]}” → key ${c.j} “${labels[c.j]}”`,
              value: allowed(c.j, absI) ? `score ${S ? f32(S.data[k]) : '…'}   weight ${W ? f32(W.data[k]) : '…'}` : `masked · weight ${W ? f32(W.data[k]) : '…'}`,
            };
          }}
          onpin={(c) => { sel.pos = c.i; sel.key = c.j; }} />
      </div>
    {/if}
  </div>
{/if}

<style>
  .ov { display: flex; flex-direction: column; gap: 4px; height: 100%; }
  .plot { flex: 1 1 0; min-height: 0; }
  .peak { margin: 0; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); }
  .peak .tk { display: block; white-space: pre; overflow: hidden; text-overflow: ellipsis; font-family: var(--mono); font-size: var(--fs-11); }
  .peak b { font: 500 var(--fs-13)/16px var(--mono); color: var(--ink); font-variant-numeric: tabular-nums; }
  /* a new captured value fades in; nothing in between is ever drawn */
  .xf { animation: xf var(--dur-slow) var(--ease); }
  @keyframes xf { from { opacity: 0; } }
  .attn { display: flex; flex-direction: column; gap: 8px; }
  .eq { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; font: 500 var(--fs-13)/20px var(--math); color: var(--fg-1); }
  .eq sub { font-size: 0.72em; }
  .inst { font: 500 var(--fs-12)/20px var(--mono); color: var(--fg-1); background: var(--pin-bg); padding: 2px 8px; border-radius: var(--r-control); font-variant-numeric: tabular-nums; }
  .toggle { display: inline-flex; gap: 2px; padding: 2px; background: var(--bg-2); border-radius: var(--r-control); }
  .toggle button { all: unset; cursor: pointer; padding: 2px 12px; border-radius: 6px; font: 500 var(--fs-12)/20px var(--sans); color: var(--fg-2); transition: background-color var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); }
  .toggle button:hover { color: var(--ink); }
  .toggle button:focus-visible { box-shadow: var(--focus-ring); }
  .toggle button.on { background: var(--card); color: var(--ink); box-shadow: var(--shadow-1); }
  .legend { margin: 0; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .sw.hatch { width: 12px; height: 12px; border-radius: 2px; background: repeating-linear-gradient(45deg, var(--masked) 0 1px, transparent 1px 4px); border: 1px solid var(--masked); }
  .sep { color: var(--line-2); }
  .attn.inspect { display: grid; grid-template-columns: 1fr auto; gap: 24px; align-items: start; }
  .left { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .matrix { border-left: 1px solid var(--line-1); padding: 0 16px; } /* right: the slanted key labels overhang */
  .mcap { margin: 0 0 8px; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); }
</style>
