<script lang="ts">
  // One decoder layer as a line of steps. The residual stream bypasses attention and the MLP.
  // Click to jump; amber is the step you are on, dashed steps were not captured.
  import { ORDER, type NodeId } from '../lib/layout';
  import { data, geometry, sel } from '../lib/state.svelte';

  const s = $derived(data.summary!);
  const D = $derived(s.dims);
  const g = $derived(geometry(s, sel.phase));
  const ops = $derived(Object.fromEntries((data.content?.operations ?? []).map((o) => [o.id, o])));
  let W = $state(0);
  const Y = 26, TOP = 8;
  const x = (i: number) => ((i + 0.5) * W) / ORDER.length;
  const at = (id: NodeId) => x(ORDER.indexOf(id));

  const dim = (...n: number[]) => n.join(' × ');
  const shapes = $derived.by((): Partial<Record<NodeId, string>> => {
    const q = g.queryLen, k = g.keyLen, hid = dim(q, D.hidden), none = ' · not captured';
    return {
      embed: hid, norm: hid,
      qkv: `Q ${dim(q, D.q_width)} · K, V ${dim(q, D.kv_width)}`,
      rope: `Q ${dim(D.heads, q, D.head_dim)} · K, V ${dim(D.heads, k, D.head_dim)}`,
      scores: dim(D.heads, q, k), softmax: dim(D.heads, q, k),
      weighted: dim(D.heads, q, D.head_dim) + none,
      heads: hid, add_attn: hid + none, mlp: hid + none, layer_out: hid,
    };
  });
  // a bypass leaves the line at a, runs above it, and rejoins at b
  const bypass = (a: number, b: number) => `M${a},${Y} C${a + 14},${Y} ${a + 8},${TOP} ${a + 26},${TOP} H${b - 26} C${b - 8},${TOP} ${b - 14},${Y} ${b},${Y}`;
</script>

<nav class="map" aria-label="Steps in one decoder layer" bind:clientWidth={W}>
  {#if W}
    <svg width={W} height="40" aria-hidden="true">
      <path class="line" d="M{x(0)},{Y} H{x(ORDER.length - 1)}" />
      <path class="res" d={bypass((at('embed') + at('norm')) / 2, at('add_attn'))} />
      <path class="res" d={bypass(at('add_attn') + 10, at('layer_out'))} />
      <text x={(at('norm') + at('add_attn')) / 2} y={TOP + 4}>residual stream</text>
    </svg>
  {/if}
  <ol>
    {#each ORDER as id}
      <li>
        <button type="button" class:on={sel.op === id} class:concept={ops[id]?.tier === 'conceptual'} aria-current={sel.op === id ? 'step' : undefined}
                aria-label="{ops[id]?.title}, {shapes[id]}" onclick={() => (sel.op = id)}>
          <span class="dot"></span><span class="lab">{id === 'add_attn' ? 'Add' : (ops[id]?.label ?? id)}</span>
          <span class="tip" aria-hidden="true">{shapes[id]}</span>
        </button>
      </li>
    {/each}
  </ol>
</nav>

<style>
  .map { position: relative; z-index: 10; flex: none; height: 64px; margin: 0 24px; }
  svg { position: absolute; left: 0; top: 0; fill: none; }
  .line { stroke: var(--line-2); stroke-width: 1; }
  .res { stroke: var(--res-hi); stroke-width: 1.5; }
  text { font: var(--fs-11) var(--sans); fill: var(--fg-3); text-anchor: middle; paint-order: stroke; stroke: var(--paper); stroke-width: 12px; }
  ol { position: absolute; inset: 0; display: flex; margin: 0; padding: 0; list-style: none; }
  li { flex: 1 1 0; min-width: 0; }
  button { all: unset; box-sizing: border-box; position: relative; width: 100%; height: 100%; cursor: pointer; text-align: center; border-radius: var(--r-control); }
  button:focus-visible { box-shadow: var(--focus-ring); }
  .dot { position: absolute; left: 50%; top: 26px; width: 9px; height: 9px; margin: -4.5px; border-radius: 50%; box-sizing: border-box; background: var(--fg-2);
         box-shadow: 0 0 0 4px var(--paper); transition: transform var(--dur-fast) var(--ease), background-color var(--dur-fast) var(--ease); }
  .concept .dot { background: var(--paper); border: 1.5px dashed var(--fg-2); }
  button:hover .dot { transform: scale(1.3); }
  .on .dot { background: var(--sel); transform: scale(1.3); }
  .on.concept .dot { background: var(--paper); border-color: var(--sel); }
  .lab { position: absolute; left: 0; right: 0; top: 40px; font: var(--fs-12)/16px var(--sans); color: var(--fg-3); white-space: nowrap; transition: color var(--dur-fast) var(--ease); }
  button:hover .lab { color: var(--ink); }
  .on .lab { color: var(--ink); font-weight: 500; }
  .tip { position: absolute; left: 50%; top: 62px; z-index: 30; pointer-events: none; white-space: nowrap; padding: 4px 8px; border-radius: var(--r-control);
         background: var(--card); box-shadow: inset 0 0 0 1px var(--line-2), var(--shadow-2); font: var(--fs-12)/16px var(--mono); color: var(--ink);
         opacity: 0; transform: translate(-50%, 4px); transition: opacity var(--dur-fast) var(--ease), transform var(--dur-fast) var(--ease); }
  li:first-child .tip { left: 0; transform: translate(0, 4px); }
  li:last-child .tip { left: auto; right: 0; transform: translate(0, 4px); }
  button:hover .tip, button:focus-visible .tip { opacity: 1; }
</style>
