<script lang="ts">
  // The figure: this run's tokens on one fixed row, and above them the current step.
  // Attention steps are arcs from the chosen token, one per CAPTURED value; the others show
  // their captured vectors. Values are never interpolated: rows crossfade.
  import { tick } from 'svelte';
  import { specUrl } from '../lib/api';
  import { diverging, sequential } from '../lib/color';
  import { arcAt, nearest, pickLabels, rowMax, strokeRow, weightStyle, type Pt } from '../lib/landing';
  import { allowed, f32, short } from '../lib/math';
  import { data, geometry, queryAbs, readout, sel, ui, visible, type Level } from '../lib/state.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { spec } from '../lib/view';
  import AttnNode from './AttnNode.svelte';
  import ConceptNode from './ConceptNode.svelte';
  import HeadsNode from './HeadsNode.svelte';
  import QKVNode from './QKVNode.svelte';
  import RopeNode from './RopeNode.svelte';
  import VecNode from './VecNode.svelte';
  import WeightedNode from './WeightedNode.svelte';
  import Tabs from './ui/Tabs.svelte';

  const HEAD = 72, FLAT = 48, TILT = 88, LEFT = 64, RIGHT = 88, FADE_MS = 320;

  let W = $state(0), H = $state(0);
  const s = $derived(data.summary!);
  const g = $derived(geometry(s, sel.phase));
  const q = $derived(queryAbs(s));
  const op = $derived(data.content?.operations.find((o) => o.id === sel.op) ?? null);
  const arcs = $derived(!sel.op || sel.op === 'scores' || sel.op === 'softmax' || sel.op === 'heads');
  const mode = $derived<Level>(!sel.op ? 'overview' : sel.level === 'inspect' ? 'inspect' : arcs ? sel.level : 'focus');

  // ---- the token row: the prompt, then the first generated token ----
  const tokens = $derived([...s.prompt_tokens, ...s.generated_tokens.slice(0, 1)]);
  // Text can be missing from the stored run; then the real token id is shown.
  const labels = $derived(tokens.map((t) => (t.text == null ? `#${t.id}` : visible(t.text))));
  const colW = $derived(Math.max(1, (W - LEFT - RIGHT) / tokens.length));
  const tilt = $derived(Math.max(...labels.map((l) => [...l].length)) * 7.4 > colW - 6);
  const dense = $derived(tilt && colW < 17); // tilted labels would touch
  const baseY = $derived(H - (tilt ? TILT : FLAT));
  const pts = $derived<Pt[]>(tokens.map((_, i) => ({ x: LEFT + (i + 0.5) * colW, y: baseY })));
  const sceneH = $derived(Math.max(0, baseY - HEAD - 16));
  const detailH = $derived(mode === 'overview' ? 0 : arcs && mode === 'focus' ? sceneH * 0.58 : sceneH);
  const lift = $derived(2 * (sceneH - detailH)); // a quadratic peaks at half its control height

  // ---- the captured row(s) behind the arcs ----
  const want = $derived(!arcs || mode === 'inspect' ? null
    : sel.op === 'heads' ? spec('attention_weights', `0,:,${sel.pos},:`)
    : spec(sel.op === 'scores' ? 'attention_scores' : 'attention_weights', `0,${sel.head},${sel.pos},:`));
  const sl = useSlice(() => want);
  type Scene = { rows: Float32Array; K: number; q: number; head: number; signed: boolean; max: number };
  // Only a slice that belongs to the current selection counts; an older one is never relabelled.
  const scene = $derived.by((): Scene | null => {
    if (!want || !sl.value || specUrl(sl.value.spec) !== specUrl(want)) return null;
    const rows = sl.value.data, K = g.keyLen;
    let max = 0;
    for (let k = 0; k < rows.length; k += K) max = Math.max(max, rowMax(rows.subarray(k, k + K), q));
    return { rows, K, q, head: rows.length > K ? sel.head : 0, signed: want.name === 'attention_scores', max };
  });
  const own = (sc: Scene) => sc.rows.subarray(sc.head * sc.K, (sc.head + 1) * sc.K);
  const row = $derived(scene ? own(scene) : null);
  const byValue = $derived(row ? Array.from(row.keys()).filter((j) => j !== q && allowed(j, q)).sort((a, b) => row[b] - row[a]) : []);
  // hovering the query itself or a masked token singles out no arc
  const focusKey = $derived(sel.hoverKey != null && sel.hoverKey !== q && allowed(sel.hoverKey, q) ? sel.hoverKey : sel.key);
  const tagKey = $derived(focusKey ?? byValue[0] ?? null);
  const labelled = $derived(dense ? pickLabels([focusKey, q, sel.key, ...byValue.slice(0, 5)].filter((j) => j != null), colW, 20) : null);

  // ---- canvas ----
  let canvas: HTMLCanvasElement;
  let cur: Scene | null = null, prev: Scene | null = null, fadeAt = 0, raf = 0;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  function paint(ctx: CanvasRenderingContext2D, sc: Scene, mul: number, only: number | null) {
    const c = [diverging(ui.theme, -1, 1), diverging(ui.theme, 1, 1), sequential(ui.theme, 1)];
    const color = (v: number) => (sc.signed ? c[v < 0 ? 0 : 1] : c[2]);
    const back = mul * (only == null ? 1 : 0.25);
    for (let hh = 0; hh * sc.K < sc.rows.length; hh++)
      if (hh !== sc.head) strokeRow(ctx, pts, sc.q, sc.rows.subarray(hh * sc.K, (hh + 1) * sc.K), color, back * 0.22, lift, sc.max);
    strokeRow(ctx, pts, sc.q, own(sc), color, back, lift, sc.max);
    if (only == null) return;
    const cs = getComputedStyle(canvas), ink = cs.getPropertyValue(only === sel.key ? '--sel' : '--ink').trim();
    strokeRow(ctx, pts, sc.q, own(sc), () => ink, mul, lift, sc.max, only);
  }
  function draw(now: number) {
    raf = 0;
    const ctx = canvas?.getContext('2d');
    if (!ctx) return;
    const dpr = devicePixelRatio || 1, cw = Math.round(W * dpr), ch = Math.round(H * dpr);
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const t = ui.motion && !reduced ? Math.min(1, (now - fadeAt) / FADE_MS) : 1;
    if (prev && t < 1) paint(ctx, prev, 1 - t, null);
    if (cur) paint(ctx, cur, t, focusKey);
    ctx.globalAlpha = 1;
    if (t < 1) kick(); else prev = null;
  }
  function kick() { if (!raf) raf = requestAnimationFrame(draw); }

  $effect(() => {
    // while the next row loads, keep the one on screen; clear it if there is nothing to come
    if (scene) { prev = cur; cur = scene; fadeAt = performance.now(); }
    else if (!want || sl.error) prev = cur = null;
    kick();
  });
  $effect(() => { void W; void H; void pts; void lift; void ui.theme; void focusKey; void sel.key; kick(); });
  $effect(() => () => { cancelAnimationFrame(raf); raf = 0; });

  // ---- pointer and keyboard ----
  function hover(i: number | null) {
    sel.hoverKey = i != null && i < g.keyLen ? i : null;
    if (i == null) { readout.current = null; return; }
    const v = row && i < row.length ? row[i] : null;
    if (v == null) {
      const t = tokens[i];
      readout.current = { where: `position ${i} · id ${t.id} · ${t.role}`, value: `“${labels[i]}”`, note: i === s.dims.prompt_len ? 'first generated token: its own forward pass' : undefined };
      return;
    }
    const ok = allowed(i, q);
    readout.current = {
      where: `${sel.phase} · layer ${sel.layer} · head ${sel.head} · query ${q} “${labels[q]}” → key ${i} “${labels[i]}”`,
      value: ok ? `${scene!.signed ? 'score' : 'weight'} ${f32(v)}` : 'masked',
      note: ok ? undefined : 'a later token: this query is not allowed to read it',
    };
  }
  function pick(i: number) {
    const gen = i >= s.dims.prompt_len;
    sel.phase = gen ? 'generated' : 'prefill';
    sel.pos = gen ? 0 : i;
    sel.key = null;
    hover(null); // the readout still names the old query
  }
  function hit(e: MouseEvent): number {
    if (!scene) return -1;
    const b = canvas.getBoundingClientRect(), p = { x: e.clientX - b.left, y: e.clientY - b.top };
    const seen = byValue.filter((j) => weightStyle(Math.abs(row![j]), scene.max).alpha > 0.03);
    const j = arcAt(pts, q, seen, p, lift, 8);
    return j >= 0 ? j : nearest(pts.slice(0, g.keyLen), p, 24);
  }
  let over = $state(-1);
  function onMove(e: PointerEvent) { const j = hit(e); if (j !== over) { over = j; hover(j < 0 ? null : j); } }
  function onLeave() { over = -1; hover(null); }
  function onClick(e: MouseEvent) {
    const j = hit(e);
    if (j >= 0 && j !== q && allowed(j, q)) sel.key = sel.key === j ? null : j;
  }
  let list: HTMLDivElement;
  async function onKey(e: KeyboardEvent) {
    const to: Record<string, number> = { ArrowLeft: q - 1, ArrowRight: q + 1, Home: 0, End: tokens.length - 1 };
    if (!(e.key in to) || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault(); e.stopPropagation(); // on the token row, arrows move the token, not the step
    pick(Math.max(0, Math.min(tokens.length - 1, to[e.key])));
    await tick();
    (list.children[q] as HTMLElement | undefined)?.focus();
  }

  const title = $derived(op ? op.title : `Where “${labels[q]}” looks`);
  const caption = $derived.by(() => {
    const at = `Layer ${sel.layer}`;
    if (arcs && sl.error) return `Could not load this row: ${sl.error}`;
    if (!arcs) return `${at} · token “${labels[q]}”, position ${q}`;
    if (mode === 'inspect') return `${at} · head ${sel.head}`;
    if (q === 0) return `${at} · head ${sel.head} · the first token can only read itself, so it has no arcs`;
    if (sel.op === 'heads') return `${at} · captured weights of all ${s.dims.heads} heads, head ${sel.head} on top · one scale for all heads, set by the largest weight on another token`;
    if (sel.op === 'scores') return `${at} · head ${sel.head} · captured scores, rose above zero and blue below · scaled to the largest size on another token · hatched: later tokens, masked`;
    return `${at} · head ${sel.head} · captured attention weights, scaled to the largest on another token`;
  });
  const TABS = { arcs: [{ value: 'overview', label: 'Arcs' }, { value: 'focus', label: 'Arcs + numbers' }, { value: 'inspect', label: 'Inspect' }],
                 vec: [{ value: 'focus', label: 'Vectors' }, { value: 'inspect', label: 'Inspect' }] } as { [k: string]: { value: Level; label: string }[] };
  const dw = $derived(arcs && mode === 'focus' && sel.op !== 'heads' ? colW * g.keyLen : W - 48);
  const dx = $derived(arcs && mode === 'focus' && sel.op !== 'heads' ? LEFT : 24);
</script>

<div class="stage" bind:clientWidth={W} bind:clientHeight={H}>
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions (pointer shortcut; every token is also a button) -->
  <canvas bind:this={canvas} aria-hidden="true" class:hot={over >= 0} onpointermove={onMove} onpointerleave={onLeave} onclick={onClick}></canvas>

  <header>
    <div class="txt"><h2>{title}</h2><p>{caption}</p></div>
    {#if sel.op && sel.op !== 'add_attn' && sel.op !== 'mlp'}
      <Tabs label="Detail" items={arcs ? TABS.arcs : TABS.vec} bind:value={() => mode, (v) => (sel.level = v)} />
    {/if}
  </header>

  {#if W && sel.op && mode !== 'overview'}
    {#key sel.op + mode}
      <div class="detail" style:left="{dx}px" style:width="{dw}px" style:height="{detailH}px" style:top="{HEAD}px">
        {#if sel.op === 'embed' || sel.op === 'norm' || sel.op === 'layer_out'}
          <VecNode op={sel.op} level={mode} w={dw} h={detailH} />
        {:else if sel.op === 'qkv'}
          <QKVNode level={mode} w={dw} h={detailH} />
        {:else if sel.op === 'rope'}
          <RopeNode level={mode} w={dw} h={detailH} />
        {:else if sel.op === 'scores' || sel.op === 'softmax'}
          <AttnNode op={sel.op} level={mode} w={dw} h={detailH} bare={mode === 'focus'} />
        {:else if sel.op === 'weighted'}
          <WeightedNode level={mode} w={dw} h={detailH} />
        {:else if sel.op === 'heads'}
          <HeadsNode level={mode} w={dw} h={detailH} />
        {:else if sel.op === 'add_attn' || sel.op === 'mlp'}
          <ConceptNode op={sel.op} level={mode} w={dw} h={detailH} />
        {/if}
      </div>
    {/key}
  {/if}

  {#if W}
    {#if row && row.length > q}
      <span class="tag" style:left="{pts[q].x + 10}px" style:top="{baseY - 28}px" title="this token's captured {scene!.signed ? 'score' : 'weight'} on itself">self {short(row[q])}</span>
      {#if tagKey != null && tagKey !== q && allowed(tagKey, q) && tagKey < row.length}
        <span class="tag end" class:pin={tagKey === sel.key} style:left="{Math.max(4, pts[tagKey].x - 62)}px" style:top="{baseY - 28}px"
              title={focusKey == null ? 'the largest value on another token; the pick is derived, the value is captured' : undefined}>{short(row[tagKey])}</span>
      {/if}
    {/if}
    <div class="tokens" class:tilt role="listbox" aria-label="Tokens" aria-orientation="horizontal" tabindex="-1" bind:this={list} style:top="{baseY - 12}px" onkeydown={onKey}>
      {#each tokens as t, i}
        <button type="button" class="tok {t.role}" class:sel={i === q} class:key={i === sel.key} class:hk={i === sel.hoverKey}
                class:gen={i === s.dims.prompt_len} class:masked={sel.op === 'scores' && i > q} class:noText={t.text == null}
                role="option" aria-selected={i === q} tabindex={i === q ? 0 : -1} aria-label="{labels[i]}, position {i}"
                style:left="{LEFT + i * colW}px" style:width="{colW}px"
                onclick={() => pick(i)} onpointerenter={() => hover(i)} onpointerleave={() => hover(null)} onfocus={() => hover(i)} onblur={() => hover(null)}>
          <span class="dot"></span>
          {#if !labelled || labelled.has(i)}<span class="lab">{labels[i]}</span>{/if}
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .stage { position: relative; width: 100%; height: 100%; overflow: hidden; background: var(--paper); background-image: var(--grid);
           border: 1px solid var(--line-1); border-radius: var(--r-card); }
  canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
  canvas.hot { cursor: pointer; }

  header { position: absolute; left: 24px; right: 16px; top: 12px; display: flex; align-items: flex-start; gap: 24px; pointer-events: none; }
  header > :global(*) { pointer-events: auto; }
  .txt { flex: 1; min-width: 0; }
  h2 { margin: 0; font: 500 var(--fs-16)/24px var(--sans); color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .txt p { margin: 0; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); }

  .detail { position: absolute; overflow: auto; animation: in var(--dur-slow) var(--ease) both; }
  @keyframes in { from { opacity: 0; } }

  .tag { position: absolute; z-index: 2; padding: 0 4px; border-radius: var(--r-4); background: var(--card); box-shadow: inset 0 0 0 1px var(--line-2); font: 500 var(--fs-11)/16px var(--mono);
         font-variant-numeric: tabular-nums; color: var(--fg-2); white-space: nowrap; }
  .tag.end { width: 56px; text-align: right; color: var(--ink); }
  .tag.pin { box-shadow: inset 0 0 0 1px var(--sel); }

  .tokens { position: absolute; left: 0; right: 0; bottom: 0; }
  .tok { all: unset; box-sizing: border-box; position: absolute; top: 0; height: 40px; cursor: pointer; text-align: center; border-radius: var(--r-control); color: var(--fg-2); }
  .tilt .tok { height: 28px; }
  .tok:focus-visible { box-shadow: var(--focus-ring); }
  .dot { position: absolute; left: 50%; top: 12px; width: 5px; height: 5px; margin: -2.5px; border-radius: 50%; background: currentColor;
         transition: transform var(--dur-fast) var(--ease); }
  .lab { position: absolute; left: 0; right: 0; top: 20px; font: var(--fs-12)/16px var(--mono); white-space: pre; overflow: hidden; text-overflow: ellipsis; }
  .tilt .lab { left: auto; right: 50%; max-width: 80px; transform: rotate(-45deg); transform-origin: top right; }
  /* the chat wrapper, not the user's words: present but quiet */
  .template, .special { color: var(--fg-3); }
  .gen { color: var(--gen); }
  .gen::before { content: ''; position: absolute; left: 0; top: 4px; height: 16px; border-left: 1px dashed var(--line-2); }
  .tok:hover, .tok.hk { color: var(--ink); }
  .tok:hover .dot, .tok.hk .dot, .tok.sel .dot, .tok.key .dot { transform: scale(1.6); }
  .tok.sel, .tok.key { color: var(--sel); }
  .tok.sel .lab { font-weight: 600; }
  .masked::after { content: ''; position: absolute; left: 0; right: 0; top: 4px; height: 16px; opacity: 0.5;
                   background: repeating-linear-gradient(45deg, var(--masked) 0 1px, transparent 1px 5px); }
</style>
