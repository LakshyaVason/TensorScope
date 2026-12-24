<script lang="ts">
  // The decoder layer as a dataflow graph. Nodes expand in place (overview → focus →
  // inspect); everything else compresses but stays where it was. Edges are the real
  // dataflow: residual spine, branch into RMSNorm, Q/K/V lanes, V bypassing the score
  // path, merge back through W_o into the residual add, MLP branch, layer output.
  import { Tween } from 'svelte/motion';
  import { untrack } from 'svelte';
  import { cubicInOut } from 'svelte/easing';
  import { layout, NODES, ORDER, type NodeId, type Rect } from '../lib/layout';
  import { data, geometry, queryAbs, sel, tokenAt, ui, visible } from '../lib/state.svelte';
  import VecNode from './VecNode.svelte';
  import QKVNode from './QKVNode.svelte';
  import RopeNode from './RopeNode.svelte';
  import AttnNode from './AttnNode.svelte';
  import WeightedNode from './WeightedNode.svelte';
  import HeadsNode from './HeadsNode.svelte';
  import ConceptNode from './ConceptNode.svelte';

  const HEADER = 24;
  const CAPTION = 24; // room under the figure for its caption
  let W = $state(0), H = $state(0);
  const s = $derived(data.summary!);
  const ops = $derived(Object.fromEntries((data.content?.operations ?? []).map((o) => [o.id, o])));
  const focus = $derived(sel.op as NodeId | null);
  const target = $derived(W && H ? layout(W, H - CAPTION, focus, sel.level === 'inspect') : null);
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

  // Each edge keeps its endpoints so its midpoint (where the shape label sits) is exact:
  // 'c' is a symmetric S-curve (midpoint = chord midpoint), 'd' turns down into the target,
  // 'l' is straight.
  type Kind = 'res' | 'flow' | 'q' | 'k' | 'v';
  type Edge = { id: string; kind: Kind; shape: 'c' | 'd' | 'l'; a: [number, number]; b: [number, number]; from: NodeId; to: NodeId; label?: string };
  const D = $derived(s.dims);
  const g = $derived(geometry(s, sel.phase));
  const x = (a: number | string, b: number | string, c?: number | string) => [a, b, c].filter((v) => v != null).join('\u2009×\u2009');
  const edges = $derived.by((): Edge[] => {
    if (!R) return [];
    const sy = lane[3], r = R, T = g.queryLen;
    const hid = x(T, D.hidden);
    const E = (id: string, kind: Kind, shape: Edge['shape'], a: [number, number], b: [number, number], from: NodeId, to: NodeId, label?: string): Edge =>
      ({ id, kind, shape, a, b, from, to, label });
    return [
      E('res1', 'res', 'l', [r.embed.x + r.embed.w, sy], [r.add_attn.x, sy], 'embed', 'add_attn', hid),
      E('br1', 'flow', 'l', [r.norm.x + r.norm.w / 2, sy], [r.norm.x + r.norm.w / 2, r.norm.y + r.norm.h], 'embed', 'norm'),
      // the normed vector feeds all three projections
      E('nq', 'flow', 'c', [r.norm.x + r.norm.w, mid(r.norm)], [r.qkv.x, clamp(lane[0], r.qkv)], 'norm', 'qkv'),
      E('nk', 'flow', 'c', [r.norm.x + r.norm.w, mid(r.norm)], [r.qkv.x, clamp(lane[1], r.qkv)], 'norm', 'qkv', hid),
      E('nv', 'flow', 'c', [r.norm.x + r.norm.w, mid(r.norm)], [r.qkv.x, clamp(lane[2], r.qkv)], 'norm', 'qkv'),
      E('q', 'q', 'c', [r.qkv.x + r.qkv.w, clamp(lane[0], r.qkv)], [r.rope.x, clamp(lane[0], r.rope)], 'qkv', 'rope', x(T, D.q_width)),
      E('k', 'k', 'c', [r.qkv.x + r.qkv.w, clamp(lane[1], r.qkv)], [r.rope.x, clamp(lane[1], r.rope)], 'qkv', 'rope', x(T, D.kv_width)),
      E('v', 'v', 'c', [r.qkv.x + r.qkv.w, clamp(lane[2], r.qkv)], [r.rope.x, clamp(lane[2], r.rope)], 'qkv', 'rope', x(T, D.kv_width)),
      E('q2', 'q', 'c', [r.rope.x + r.rope.w, clamp(lane[0], r.rope)], [r.scores.x, clamp(lane[0], r.scores)], 'rope', 'scores', x(D.heads, T, D.head_dim)),
      E('k2', 'k', 'c', [r.rope.x + r.rope.w, clamp(lane[1], r.rope)], [r.scores.x, clamp(lane[1], r.scores)], 'rope', 'scores', x(D.heads, g.keyLen, D.head_dim)),
      E('v2', 'v', 'c', [r.rope.x + r.rope.w, clamp(lane[2], r.rope)], [r.weighted.x, clamp(lane[2], r.weighted)], 'rope', 'weighted', x(D.heads, g.keyLen, D.head_dim)),
      E('ss', 'flow', 'c', [r.scores.x + r.scores.w, mid(r.scores)], [r.softmax.x, mid(r.softmax)], 'scores', 'softmax', x(D.heads, T, g.keyLen)),
      E('sw', 'flow', 'c', [r.softmax.x + r.softmax.w, mid(r.softmax)], [r.weighted.x, clamp(mid(r.softmax), r.weighted)], 'softmax', 'weighted', x(D.heads, T, g.keyLen)),
      E('wh', 'flow', 'c', [r.weighted.x + r.weighted.w, mid(r.weighted)], [r.heads.x, mid(r.heads)], 'weighted', 'heads', x(T, D.q_width)),
      E('ha', 'flow', 'd', [r.heads.x + r.heads.w, mid(r.heads)], [r.add_attn.x + r.add_attn.w / 2, r.add_attn.y], 'heads', 'add_attn', hid),
      E('res2', 'res', 'l', [r.add_attn.x + r.add_attn.w, sy], [r.layer_out.x, sy], 'add_attn', 'layer_out', hid),
      E('br2', 'flow', 'l', [r.mlp.x + r.mlp.w / 2, sy], [r.mlp.x + r.mlp.w / 2, r.mlp.y + r.mlp.h], 'add_attn', 'mlp'),
      E('mo', 'flow', 'd', [r.mlp.x + r.mlp.w, mid(r.mlp)], [r.layer_out.x + r.layer_out.w / 2, r.layer_out.y], 'mlp', 'layer_out', hid),
      E('res3', 'res', 'l', [r.layer_out.x + r.layer_out.w, sy], [r.stack.x, sy], 'layer_out', 'stack', hid),
    ];
  });
  function pathOf(e: Edge): string {
    const [[ax, ay], [bx, by]] = [e.a, e.b];
    if (e.shape === 'l') return `M${ax},${ay} L${bx},${by}`;
    if (e.shape === 'd') return `M${ax},${ay} C${bx},${ay} ${bx},${ay} ${bx},${by}`;
    const dx = Math.max(10, (bx - ax) / 2);
    return `M${ax},${ay} C${ax + dx},${ay} ${bx - dx},${by} ${bx},${by}`;
  }
  // an edge whose run is too short to read as a line is not drawn at all
  const run = (e: Edge) => (e.shape === 'c' ? Math.abs(e.b[0] - e.a[0]) : Math.hypot(e.b[0] - e.a[0], e.b[1] - e.a[1]));
  const drawn = $derived(edges.filter((e) => run(e) >= 16));
  const LANE: Partial<Record<Kind, string>> = { q: 'q ', k: 'k ', v: 'v ' };
  // tensor-shape annotations at each edge's midpoint. When the edge is too short for its
  // label, the label stacks just above the source block's header instead. When a block
  // is focused, edges that do not touch it stay unlabelled.
  const labels = $derived.by(() => {
    if (!R) return [];
    // stacked labels: count per source first so the first edge (q) sits on top, in lane order
    const total: Record<string, number> = {}, above: Record<string, number> = {};
    for (const e of edges) if (e.label && e.kind !== 'res' && run(e) < e.label.length * 7 + 16 && e.shape !== 'd') total[e.from] = (total[e.from] ?? 0) + 1;
    return edges.flatMap((e) => {
      if (!e.label) return [];
      if (focus && e.from !== focus && e.to !== focus) return [];
      const [[ax, ay], [bx, by]] = [e.a, e.b];
      // a 'd' edge ends in a vertical drop: label it beside that drop, not on its corner
      if (e.shape === 'd') { const top = Math.max(ay, R[e.from].y + R[e.from].h); return [{ id: e.id, x: bx - 6, y: (top + by) / 2, text: e.label, anchor: 'end' }]; }
      if (run(e) >= e.label.length * 7 + 16) return [{ id: e.id, x: (ax + bx) / 2, y: (ay + by) / 2, text: e.label, anchor: 'middle' }];
      if (e.kind === 'res') return []; // the spine already carries its shape
      const src = R[e.from], n = (above[e.from] = (above[e.from] ?? 0) + 1);
      const y = src.y - 8 - (total[e.from] - n) * 14; // text baseline is y + 4
      return y < 8 ? [] : [{ id: e.id, x: src.x + 8, y, text: (LANE[e.kind] ?? '') + e.label, anchor: 'start' }];
    });
  });

  // ── guided flow: particles travel the real edges in computation order ─────────
  const STAGES: { edges: string[]; lights: NodeId[] }[] = [
    { edges: ['res1', 'br1'], lights: ['norm'] },
    { edges: ['nq', 'nk', 'nv'], lights: ['qkv'] },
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
  const model = $derived(String(s.verification.model ?? 'this model'));

  function levelOf(id: NodeId): string {
    if (!focus) return 'overview';
    return id === focus ? sel.level : 'compact';
  }
  // ── pointer feedback: hovered node / edge, cursor spotlight ───────────────────
  let hoverNode = $state<NodeId | null>(null);
  let hoverEdge = $state<string | null>(null);
  let spot = $state(false);
  let tip = $state({ x: 0, y: 0 });
  // edges touching the hovered node; these light up, everything else recedes
  const hot = $derived(new Set(hoverNode ? edges.filter((e) => e.from === hoverNode || e.to === hoverNode).map((e) => e.id) : []));
  const edgeLabel = $derived(hoverEdge ? edges.find((e) => e.id === hoverEdge)?.label : undefined);
  let el: HTMLDivElement;
  // shortcut: box cached on pointerenter, so a scroll while inside offsets the spotlight until re-entry
  let box: DOMRect | null = null, px = 0, py = 0, frame = 0;
  function enter(e: PointerEvent) { box = el.getBoundingClientRect(); spot = true; move(e); }
  function move(e: PointerEvent) {
    px = e.clientX; py = e.clientY;
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (!box) return;
      const mx = px - box.left, my = py - box.top;
      el.style.setProperty('--mx', `${mx}px`);
      el.style.setProperty('--my', `${my}px`);
      if (hoverEdge) tip = { x: mx, y: my };
    });
  }
  function leave() { spot = false; box = null; hoverEdge = null; }

  function open(id: NodeId) {
    if (id === 'stack') return;
    if (sel.op !== id) { sel.op = id; sel.level = 'focus'; }
  }
</script>

<div class="diagram" class:spot class:hovering={hoverNode != null} bind:this={el} bind:clientWidth={W} bind:clientHeight={H}
     onpointerenter={enter} onpointermove={move} onpointerleave={leave}>
  {#if R}
    <svg class="edges" width={W} height={H}>
      <defs>
        {#each ['res', 'flow', 'q', 'k', 'v', 'hot'] as k}
          <marker id="arrow-{k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0,1 L7,4 L0,7 z" class="head {k}" />
          </marker>
        {/each}
      </defs>
      {#each drawn as e (e.id)}
        {@const on = hot.has(e.id)}
        <path bind:this={paths[e.id]} d={pathOf(e)} class="e {e.kind}" class:hot={on} class:edgehov={hoverEdge === e.id}
              class:dim={hoverNode != null && !on} marker-end="url(#arrow-{on ? 'hot' : e.kind})" />
      {/each}
      <!-- wide invisible strokes so thin edges are easy to hover -->
      {#each drawn as e (e.id)}
        <path class="hit" d={pathOf(e)} role="presentation" onpointerenter={() => (hoverEdge = e.id)} onpointerleave={() => (hoverEdge = null)} />
      {/each}
      <text class="spine" class:dim={hoverNode != null} x={Math.max(R.embed.x + R.embed.w, R.norm.x + R.norm.w / 2) + 8} y={lane[3] - 8}>residual stream</text>
      {#each labels as l (l.id)}
        <text class="shape" class:hot={hot.has(l.id)} class:dim={hoverNode != null && !hot.has(l.id)} text-anchor={l.anchor} x={l.x} y={l.y + 4}>{l.text}</text>
      {/each}
      {#each particles as p}
        <circle class="pt" cx={p.x} cy={p.y} r="4" />
        {#if p.kind === 'res' || p.kind === 'flow'}<text class="ptl" x={p.x} y={p.y - 9}>{tokenLabel}</text>{/if}
      {/each}
    </svg>
    {#each Object.keys(NODES) as id (id)}
      {@const n = id as NodeId}
      {@const r = R[n]}
      {@const t = target!.rects[n]}
      {@const lv = levelOf(n)}
      {@const tiny = lv === 'compact' && (t.w < 70 || t.h < 44)}
      <div class="node {n}" class:focused={n === focus} class:compact={lv === 'compact'} class:tiny class:lit={lit.has(n)} class:hov={hoverNode === n && n !== 'stack'} class:narrow={n !== focus && t.w < 100}
           class:concept={ops[n]?.tier === 'conceptual' && n !== 'weighted'} class:spine={NODES[n].lanes[0] === 3}
           style:left="{r.x}px" style:top="{r.y}px" style:width="{r.w}px" style:height="{r.h}px"
           onclick={() => open(n)} role="button" tabindex={n === 'stack' ? -1 : 0} onkeydown={(e) => e.key === 'Enter' && open(n)}
           onpointerenter={() => (hoverNode = n)} onpointerleave={() => (hoverNode = null)}
           onfocus={() => (hoverNode = n)} onblur={() => (hoverNode = null)}>
        {#if n === 'stack'}
          <div class="stack">
            <div class="plates" role="slider" aria-valuemin="0" aria-valuemax={s.dims.layers - 1} aria-valuenow={sel.layer} tabindex="0">
              {#each Array(s.dims.layers) as _, l}
                <button class="plate" class:on={l === sel.layer} aria-label="layer {l}" onclick={(e) => { e.stopPropagation(); sel.layer = l; }}></button>
              {/each}
              <span class="bar" aria-hidden="true" style:height="{100 / s.dims.layers}%" style:transform="translateY({sel.layer * 100}%)"></span>
            </div>
            <span class="sl">layer<br />{sel.layer}<br />0–{s.dims.layers - 1}</span>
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
    {#if hoverEdge && edgeLabel}<div class="tip" role="tooltip" style:left="{tip.x}px" style:top="{tip.y}px">{edgeLabel}</div>{/if}
    <p class="caption"><span>Fig.</span> One decoder layer of {model}, layer {sel.layer} (layers 0–{s.dims.layers - 1}). Edge labels are this run’s tensor shapes.</p>
  {/if}
</div>

<style>
  /* the figure: SDS card on a faint dot grid, caption underneath */
  .diagram { position: relative; width: 100%; height: 100%; overflow: hidden; background: var(--paper); background-image: var(--grid);
             border: 1px solid var(--line-2); border-radius: var(--r-card);
             --spot: var(--sds-color-black-100); --mx: -999px; --my: -999px; }
  :global([data-theme='dark']) .diagram { --spot: var(--sds-color-white-100); }
  /* cursor spotlight: one painted layer under everything, moved by two CSS vars */
  .diagram::before { content: ''; position: absolute; inset: 0; pointer-events: none; opacity: 0;
                     background: radial-gradient(220px circle at var(--mx) var(--my), var(--spot), transparent 70%);
                     transition: opacity var(--dur-slow) var(--ease); }
  .diagram.spot::before { opacity: 1; }
  .caption { position: absolute; left: 16px; bottom: 4px; margin: 0; font: var(--fs-12)/16px var(--sans); color: var(--fg-2); white-space: nowrap; }
  .caption span { font-weight: 500; color: var(--fg-1); }
  .edges { position: absolute; inset: 0; pointer-events: none; }
  .e { fill: none; stroke-width: 1.25; transition: stroke var(--dur-fast) var(--ease), opacity var(--dur-fast) var(--ease); }
  .e.res { stroke: var(--res-hi); stroke-width: 3; }
  .e.flow { stroke: var(--fg-2); }
  .head { fill: var(--fg-2); } .head.res { fill: var(--res-hi); } .head.hot { fill: var(--ink); }
  .head.q { fill: var(--q); } .head.k { fill: var(--k); } .head.v { fill: var(--v); }
  .e.q { stroke: var(--q); } .e.k { stroke: var(--k); } .e.v { stroke: var(--v); }
  .e.edgehov { stroke-width: 2.25; } .e.res.edgehov { stroke-width: 4; }
  /* edges of the hovered node: ink, thicker, dashes flowing toward the target */
  .e.hot { stroke: var(--ink); stroke-width: 1.75; stroke-dasharray: 6 6; animation: flow 800ms linear infinite; }
  .e.res.hot { stroke-width: 3.5; }
  @keyframes flow { from { stroke-dashoffset: 0; } to { stroke-dashoffset: -12; } }
  .dim { opacity: 0.35; }
  .hit { fill: none; stroke: transparent; stroke-width: 12; pointer-events: stroke; cursor: default; }
  .spine { font: var(--fs-12) var(--sans); fill: var(--fg-2); transition: opacity var(--dur-fast) var(--ease); }
  .shape { font: var(--fs-11) var(--mono); fill: var(--fg-2); paint-order: stroke; stroke: var(--paper); stroke-width: 8px; stroke-linejoin: round;
           transition: opacity var(--dur-fast) var(--ease), fill var(--dur-fast) var(--ease); }
  .shape.hot { fill: var(--ink); }
  .pt { fill: var(--ink); stroke: var(--paper); stroke-width: 1.5; }
  .ptl { font: 500 var(--fs-11) var(--mono); fill: var(--ink); text-anchor: middle; paint-order: stroke; stroke: var(--paper); stroke-width: 4px; white-space: pre; }
  /* SDS tooltip: card, hairline, drop shadow 200 */
  .tip { position: absolute; z-index: 5; pointer-events: none; transform: translate(12px, calc(-100% - 8px)); white-space: nowrap;
         padding: 4px 8px; background: var(--card); border: 1px solid var(--line-2); border-radius: var(--r-control); box-shadow: var(--shadow-2);
         font: var(--fs-12)/16px var(--mono); color: var(--ink); animation: fade var(--dur-fast) var(--ease) both; }

  .node { position: absolute; background: var(--card); border: 1px solid var(--line-2); border-radius: var(--r-card); box-shadow: var(--shadow-1);
          overflow: hidden; cursor: pointer; display: flex; flex-direction: column;
          transition: transform var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease), border-color var(--dur-fast) var(--ease), background-color var(--dur-fast) var(--ease); }
  .node.hov:not(.focused) { transform: var(--lift); box-shadow: var(--shadow-3); border-color: var(--sds-color-border-default-secondary); }
  .node.tiny { border-radius: var(--r-control); }
  .node.focused { cursor: default; border-color: var(--sds-color-border-default-secondary); border-radius: var(--r-card); box-shadow: var(--shadow-2); z-index: 2; }
  .node.concept { border-style: dashed; background-color: var(--paper); box-shadow: none; }
  .node.add_attn:not(.focused) { border-radius: 50%; border-color: var(--ink); justify-content: center; }
  .plus { margin: auto; width: 12px; height: 12px; fill: none; stroke: var(--ink); stroke-width: 1.5; }
  /* these span whole lanes so their edges line up; unfocused they are labelled lanes, not boxes,
     and their header may run into the gap beside them */
  .node.qkv:not(.focused), .node.rope:not(.focused) { background: transparent; border-color: transparent; box-shadow: none; overflow: visible; }
  .node.qkv.hov:not(.focused), .node.rope.hov:not(.focused) { border-color: var(--line-2); box-shadow: none; }
  .node.lit, .node.lit.hov { border-color: var(--sel); }
  .node.stack { background: transparent; border: none; box-shadow: none; cursor: default; overflow: visible; }
  header { display: flex; align-items: center; gap: 8px; height: 24px; padding: 0 8px; flex: none; min-width: 0; }
  .lab { font: 500 var(--fs-13) var(--sans); color: var(--ink); white-space: nowrap; }
  .narrow header { padding: 0 6px; }
  .narrow .lab { font-size: var(--fs-12); letter-spacing: -0.01em; }
  .tiny header { justify-content: center; padding: 0 4px; }
  .tiny .lab { font-size: var(--fs-11); color: var(--fg-2); overflow: hidden; text-overflow: clip; }
  .compact .lab { color: var(--fg-2); }
  .hov .lab { color: var(--ink); }
  .title { font: var(--fs-13) var(--sans); color: var(--fg-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .lv { margin-left: auto; display: inline-flex; gap: 2px; padding: 2px; background: var(--bg-2); border-radius: var(--r-control); flex: none; }
  .lv button { all: unset; cursor: pointer; padding: 0 8px; border-radius: var(--r-4); font: 500 var(--fs-11)/18px var(--sans); color: var(--fg-2);
               transition: background-color var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); }
  .lv button.on { background: var(--card); color: var(--ink); box-shadow: var(--shadow-1); }
  .lv button:hover:not(.on) { color: var(--ink); background: var(--hover); }
  .lv button:focus-visible { box-shadow: var(--focus-ring); }
  .body { padding: 4px 8px 8px; overflow: hidden; animation: fade var(--dur-slow) var(--ease) 160ms both; }
  @keyframes fade { from { opacity: 0; } to { opacity: 1; } }
  :global([data-motion='off']) .body { animation: none; }

  .stack { height: 100%; display: flex; flex-direction: column; align-items: center; gap: 8px; padding: 4px 0; }
  .sl { font: var(--fs-12)/16px var(--sans); color: var(--fg-2); text-align: center; white-space: nowrap; }
  /* a ruler of 1px ticks, one per layer; the selected layer is one amber bar that slides */
  .plates { flex: 1; display: flex; flex-direction: column; width: 70%; max-width: 40px; position: relative; }
  .plate { all: unset; flex: 1; position: relative; cursor: pointer; min-height: 2px; }
  .plate::before { content: ''; position: absolute; left: 25%; right: 25%; top: 50%; height: 1px; background: var(--line-2);
                   transition: transform var(--dur-fast) var(--ease), background-color var(--dur-fast) var(--ease); }
  .plate:hover::before { background: var(--ink); transform: scale(1.4, 2); }
  .plate::after { content: attr(aria-label); position: absolute; right: calc(100% + 8px); top: 50%; z-index: 6; pointer-events: none; white-space: nowrap;
                  padding: 2px 8px; background: var(--card); border: 1px solid var(--line-2); border-radius: var(--r-control); box-shadow: var(--shadow-2);
                  font: var(--fs-12)/16px var(--sans); color: var(--ink); opacity: 0; transform: translate(4px, -50%);
                  transition: opacity var(--dur-fast) var(--ease), transform var(--dur-fast) var(--ease); }
  .plate:hover::after, .plate:focus-visible::after { opacity: 1; transform: translate(0, -50%); }
  .plate:focus-visible { outline: 2px solid var(--focus-ring-color); outline-offset: 1px; }
  .bar { position: absolute; left: 0; right: 0; top: 0; pointer-events: none; transition: transform var(--dur-slow) var(--ease); }
  .bar::before { content: ''; position: absolute; left: 0; right: 0; top: 50%; height: 4px; margin-top: -2px; border-radius: 2px; background: var(--sel); }
</style>
