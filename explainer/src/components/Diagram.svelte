<script lang="ts">
  // The decoder layer as a dataflow graph. Nodes expand in place (overview → focus →
  // inspect); everything else compresses but stays where it was. Edges are the real
  // dataflow: residual spine, branch into RMSNorm, Q/K/V lanes, V bypassing the score
  // path, merge back through W_o into the residual add, MLP branch, layer output.
  import { Tween } from 'svelte/motion';
  import { untrack } from 'svelte';
  import { cubicInOut } from 'svelte/easing';
  import { layout, NODES, ORDER, type NodeId, type Rect } from '../lib/layout';
  import { data, queryAbs, sel, tokenAt, ui, visible } from '../lib/state.svelte';
  import VecNode from './VecNode.svelte';
  import QKVNode from './QKVNode.svelte';
  import RopeNode from './RopeNode.svelte';
  import AttnNode from './AttnNode.svelte';
  import WeightedNode from './WeightedNode.svelte';
  import HeadsNode from './HeadsNode.svelte';
  import ConceptNode from './ConceptNode.svelte';

  let W = $state(0), H = $state(0);
  const s = $derived(data.summary!);
  const ops = $derived(Object.fromEntries((data.content?.operations ?? []).map((o) => [o.id, o])));
  const focus = $derived(sel.op as NodeId | null);
  const target = $derived(W && H ? layout(W, H, focus, sel.level === 'inspect') : null);
  const tw = new Tween<{ rects: Record<NodeId, Rect>; laneMid: number[] } | null>(null, { duration: 520, easing: cubicInOut });
  $effect(() => {
    if (!target) return;
    const v = { rects: target.rects, laneMid: target.laneMid };
    const animate = ui.motion && untrack(() => tw.current != null);
    tw.set(v, { duration: animate ? 520 : 0 });
  });
  const R = $derived(tw.current?.rects);
  const lane = $derived(tw.current?.laneMid ?? [0, 0, 0, 0]);

  const clamp = (v: number, r: Rect) => Math.max(r.y + 8, Math.min(r.y + r.h - 8, v));
  const mid = (r: Rect) => r.y + r.h / 2;
  const curve = (ax: number, ay: number, bx: number, by: number) => {
    const dx = Math.max(10, (bx - ax) / 2);
    return `M${ax},${ay} C${ax + dx},${ay} ${bx - dx},${by} ${bx},${by}`;
  };
  const down = (ax: number, ay: number, bx: number, by: number) => `M${ax},${ay} C${bx},${ay} ${bx},${ay} ${bx},${by}`;

  type Edge = { id: string; d: string; kind: 'res' | 'flow' | 'q' | 'k' | 'v' };
  const edges = $derived.by((): Edge[] => {
    if (!R) return [];
    const sy = lane[3];
    const r = R;
    return [
      { id: 'res1', kind: 'res', d: `M${r.embed.x + r.embed.w},${sy} L${r.add_attn.x},${sy}` },
      { id: 'br1', kind: 'res', d: `M${r.norm.x + r.norm.w / 2},${sy} L${r.norm.x + r.norm.w / 2},${r.norm.y + r.norm.h}` },
      { id: 'nq', kind: 'flow', d: curve(r.norm.x + r.norm.w, mid(r.norm), r.qkv.x, mid(r.qkv)) },
      ...(['q', 'k', 'v'] as const).map((n, l) => ({ id: n, kind: n, d: curve(r.qkv.x + r.qkv.w, clamp(lane[l], r.qkv), r.rope.x, clamp(lane[l], r.rope)) })),
      { id: 'q2', kind: 'q' as const, d: curve(r.rope.x + r.rope.w, clamp(lane[0], r.rope), r.scores.x, clamp(lane[0], r.scores)) },
      { id: 'k2', kind: 'k' as const, d: curve(r.rope.x + r.rope.w, clamp(lane[1], r.rope), r.scores.x, clamp(lane[1], r.scores)) },
      { id: 'v2', kind: 'v' as const, d: curve(r.rope.x + r.rope.w, clamp(lane[2], r.rope), r.weighted.x, clamp(lane[2], r.weighted)) },
      { id: 'ss', kind: 'flow', d: curve(r.scores.x + r.scores.w, mid(r.scores), r.softmax.x, mid(r.softmax)) },
      { id: 'sw', kind: 'flow', d: curve(r.softmax.x + r.softmax.w, mid(r.softmax), r.weighted.x, clamp(mid(r.softmax), r.weighted)) },
      { id: 'wh', kind: 'flow', d: curve(r.weighted.x + r.weighted.w, mid(r.weighted), r.heads.x, mid(r.heads)) },
      { id: 'ha', kind: 'flow', d: down(r.heads.x + r.heads.w, mid(r.heads), r.add_attn.x + r.add_attn.w / 2, mid(r.add_attn) - 12) },
      { id: 'res2', kind: 'res', d: `M${r.add_attn.x + r.add_attn.w},${sy} L${r.layer_out.x},${sy}` },
      { id: 'br2', kind: 'res', d: `M${r.mlp.x + r.mlp.w / 2},${sy} L${r.mlp.x + r.mlp.w / 2},${r.mlp.y + r.mlp.h}` },
      { id: 'mo', kind: 'flow', d: down(r.mlp.x + r.mlp.w, mid(r.mlp), r.layer_out.x + r.layer_out.w / 2, r.layer_out.y) },
      { id: 'res3', kind: 'res', d: `M${r.layer_out.x + r.layer_out.w},${sy} L${r.stack.x},${sy}` },
    ];
  });

  // ── guided flow: particles travel the real edges in computation order ─────────
  const STAGES: { edges: string[]; lights: NodeId[] }[] = [
    { edges: ['res1', 'br1'], lights: ['norm'] },
    { edges: ['nq'], lights: ['qkv'] },
    { edges: ['q', 'k', 'v'], lights: ['rope'] },
    { edges: ['q2', 'k2', 'v2'], lights: ['scores'] },
    { edges: ['ss'], lights: ['softmax'] },
    { edges: ['sw'], lights: ['weighted'] },
    { edges: ['wh'], lights: ['heads'] },
    { edges: ['ha'], lights: ['add_attn'] },
    { edges: ['res2', 'br2'], lights: ['mlp'] },
    { edges: ['mo'], lights: ['layer_out'] },
    { edges: ['res3'], lights: ['stack'] },
  ];
  const paths: Record<string, SVGPathElement> = {};
  let stage = $state(-1);
  let particles = $state<{ x: number; y: number; kind: string }[]>([]);
  const lit = $derived(new Set(stage >= 0 ? STAGES[stage].lights : []));
  let raf = 0;
  $effect(() => {
    if (!ui.playing) { cancelAnimationFrame(raf); particles = []; return; }
    if (stage < 0) stage = 0;
    let t0 = performance.now();
    const tick = (now: number) => {
      const dur = (ui.motion ? 850 : 250) / ui.speed;
      const t = Math.min(1, (now - t0) / dur);
      const st = STAGES[stage];
      particles = st.edges.flatMap((id) => {
        const p = paths[id];
        if (!p) return [];
        const pt = p.getPointAtLength(t * p.getTotalLength());
        return [{ x: pt.x, y: pt.y, kind: edges.find((e) => e.id === id)?.kind ?? 'flow' }];
      });
      if (t >= 1) {
        t0 = now;
        if (stage < STAGES.length - 1) stage += 1;
        else if (sel.layer < s.dims.layers - 1) { sel.layer += 1; stage = 0; }
        else { ui.playing = false; stage = -1; return; }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  });
  const tokenLabel = $derived(visible(tokenAt(s, queryAbs(s))?.text ?? null));
  const pw = (kind: string) => (kind === 'q' ? s.dims.q_width : kind === 'k' || kind === 'v' ? s.dims.kv_width : s.dims.hidden);

  function levelOf(id: NodeId): string {
    if (!focus) return 'overview';
    return id === focus ? sel.level : 'compact';
  }
  function open(id: NodeId) {
    if (id === 'stack') return;
    if (sel.op !== id) { sel.op = id; sel.level = 'focus'; }
  }
  const HEADER = 24;
</script>

<div class="diagram" bind:clientWidth={W} bind:clientHeight={H}>
  {#if R}
    <div class="frame" style:left="{target!.colX[1]}px" style:top="4px" style:width="{target!.colX[11] - target!.colX[1]}px" style:height="{H - 8}px">
    </div>
    <svg class="edges" width={W} height={H}>
      {#each edges as e (e.id)}
        <path bind:this={paths[e.id]} d={e.d} class="e {e.kind}" />
      {/each}
      <text class="spine" x={R.embed.x + R.embed.w + 10} y={lane[3] - 6}>residual stream</text>
      {#each particles as p}
        {@const wd = 6 + (22 * pw(p.kind)) / s.dims.hidden}
        <rect class="pt {p.kind}" x={p.x - wd / 2} y={p.y - 5} width={wd} height="10" rx="2" />
        {#if p.kind === 'res' || p.kind === 'flow'}<text class="ptl" x={p.x} y={p.y - 9}>{tokenLabel}</text>{/if}
      {/each}
    </svg>
    {#each Object.keys(NODES) as id (id)}
      {@const n = id as NodeId}
      {@const r = R[n]}
      {@const t = target!.rects[n]}
      {@const lv = levelOf(n)}
      {@const tiny = lv === 'compact' && (t.w < 70 || t.h < 44)}
      <div class="node {n}" class:focused={n === focus} class:compact={lv === 'compact'} class:tiny class:lit={lit.has(n)}
           class:concept={ops[n]?.tier === 'conceptual' && n !== 'weighted'} class:spine={NODES[n].lanes[0] === 3}
           style:left="{r.x}px" style:top="{r.y}px" style:width="{r.w}px" style:height="{r.h}px"
           onclick={() => open(n)} role="button" tabindex={n === 'stack' ? -1 : 0} onkeydown={(e) => e.key === 'Enter' && open(n)}>
        {#if n === 'stack'}
          <div class="stack">
            <span class="sl">layers</span>
            <div class="plates" role="slider" aria-valuemin="0" aria-valuemax={s.dims.layers - 1} aria-valuenow={sel.layer} tabindex="0">
              {#each Array(s.dims.layers) as _, l}
                <button class="plate" class:on={l === sel.layer} title="layer {l}" onclick={(e) => { e.stopPropagation(); sel.layer = l; }}></button>
              {/each}
            </div>
            <span class="sl">{sel.layer} / {s.dims.layers}</span>
          </div>
        {:else}
          {#if n !== 'add_attn' || n === focus}<header>
            <span class="lab">{ops[n]?.label ?? n}</span>
            {#if n === focus}
              <span class="title">{ops[n]?.title}</span>
              <span class="lv">
                <button onclick={(e) => { e.stopPropagation(); sel.op = null; sel.level = 'overview'; }}>overview</button>
                <button class:on={sel.level === 'focus'} onclick={(e) => { e.stopPropagation(); sel.level = 'focus'; }}>focus</button>
                <button class:on={sel.level === 'inspect'} onclick={(e) => { e.stopPropagation(); sel.level = 'inspect'; }}>inspect</button>
              </span>
            {/if}
          </header>{/if}
          {#if n === 'add_attn' && n !== focus}
            <svg class="plus" viewBox="0 0 12 12" aria-hidden="true"><path d="M6 1v10M1 6h10" /></svg>
          {:else if !tiny}
            {#key lv}
              <div class="body" style:width="{t.w - 16}px" style:height="{t.h - HEADER - 12}px">
                {#if n === 'embed' || n === 'norm' || n === 'layer_out'}
                  <VecNode op={n} level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else if n === 'qkv'}
                  <QKVNode level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else if n === 'rope'}
                  <RopeNode level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else if n === 'scores' || n === 'softmax'}
                  <AttnNode op={n} level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else if n === 'weighted'}
                  <WeightedNode level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else if n === 'heads'}
                  <HeadsNode level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {:else}
                  <ConceptNode op={n as 'add_attn' | 'mlp'} level={lv} w={t.w - 16} h={t.h - HEADER - 12} />
                {/if}
              </div>
            {/key}
          {/if}
        {/if}
      </div>
    {/each}
  {/if}
</div>

<style>
  .diagram { position: relative; width: 100%; height: 100%; overflow: hidden; }
  .frame { position: absolute; border: 1px solid var(--line-1); border-radius: 10px; pointer-events: none; }
  .edges { position: absolute; inset: 0; pointer-events: none; }
  .e { fill: none; stroke-width: 1.5; }
  .e.res { stroke: var(--res); stroke-width: 3; }
  .e.flow { stroke: var(--fg-3); }
  .e.q { stroke: var(--q); } .e.k { stroke: var(--k); } .e.v { stroke: var(--v); }
  .spine { font: 11px var(--mono); fill: var(--fg-3); }
  .pt { fill: var(--fg-1); stroke: var(--bg-0); stroke-width: 1.5; }
  .ptl { font: 500 11px var(--mono); fill: var(--fg-1); text-anchor: middle; paint-order: stroke; stroke: var(--bg-0); stroke-width: 3px; white-space: pre; }
  .pt.q { fill: var(--q); } .pt.k { fill: var(--k); } .pt.v { fill: var(--v); } .pt.res { fill: var(--res-hi); }

  .node { position: absolute; background: var(--bg-1); border: 1px solid var(--line-2); border-radius: 6px; overflow: hidden; cursor: pointer;
          display: flex; flex-direction: column; box-sizing: border-box; transition: border-color 0.15s; }
  .node:hover { border-color: var(--fg-3); }
  .node.focused { cursor: default; border-color: var(--fg-2); z-index: 2; }
  .node.concept { border-style: dashed; background: transparent; }
  .node.spine.concept, .node.add_attn { background: var(--bg-0); }
  .node.add_attn:not(.focused) { border-radius: 50%; border-style: solid; justify-content: center; }
  .plus { margin: auto; width: 12px; height: 12px; fill: none; stroke: var(--fg-1); stroke-width: 1.5; }
  /* these span whole lanes so their edges line up; unfocused they are labelled lanes, not empty boxes */
  .node.qkv:not(.focused), .node.rope:not(.focused), .node.weighted:not(.focused) { background: transparent; border-color: transparent; }
  .node.qkv:not(.focused):hover, .node.rope:not(.focused):hover, .node.weighted:not(.focused):hover { border-color: var(--line-2); }
  .node.lit, .node.lit:hover { border-color: var(--sel); }
  .node.stack { background: transparent; border: none; cursor: default; }
  header { display: flex; align-items: center; gap: 8px; height: 24px; padding: 0 8px; flex: none; min-width: 0; }
  .lab { font: 500 12px var(--sans); color: var(--fg-1); white-space: nowrap; }
  .tiny header { justify-content: center; padding: 0 4px; }
  .tiny .lab { font-size: 10px; color: var(--fg-2); overflow: hidden; text-overflow: clip; }
  .compact .lab { color: var(--fg-2); }
  .title { font: 13px var(--sans); color: var(--fg-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .lv { margin-left: auto; display: inline-flex; border: 1px solid var(--line-2); border-radius: 6px; overflow: hidden; flex: none; }
  .lv button { all: unset; cursor: pointer; padding: 2px 8px; font: 11px var(--sans); color: var(--fg-2); }
  .lv button.on { background: var(--fg-1); color: var(--bg-0); }
  .lv button:hover:not(.on) { color: var(--fg-1); }
  .body { padding: 4px 8px 8px; overflow: hidden; animation: fade 0.24s ease-out 0.16s both; }
  @keyframes fade { from { opacity: 0; } to { opacity: 1; } }
  :global([data-motion='off']) .body { animation: none; }

  .stack { height: 100%; display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 4px 0; box-sizing: border-box; }
  .sl { font: 11px var(--mono); color: var(--fg-3); }
  .plates { flex: 1; display: flex; flex-direction: column; gap: 1px; width: 70%; max-width: 46px; }
  .plate { all: unset; flex: 1; background: var(--line-1); border-radius: 2px; cursor: pointer; min-height: 2px; }
  .plate:hover { background: var(--fg-3); }
  .plate.on { background: var(--sel); }
</style>
