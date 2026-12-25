<script lang="ts">
  // A·V: each allowed key's captured value vector, scaled visually by its captured weight.
  // The weighted sum itself is not retained by this capture and is drawn as an outline only.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, geometry, queryAbs, readout, sel } from '../lib/state.svelte';
  import { keyLabels, spec } from '../lib/view';
  import { allowed, absRange, f32, short } from '../lib/math';
  import { sequential } from '../lib/color';
  import { ui } from '../lib/state.svelte';

  let { level, w, h }: { level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const g = $derived(geometry(s, sel.phase));
  const abs = $derived(queryAbs(s));
  const hd = $derived(s.dims.head_dim);
  const big = $derived(level === 'focus' || level === 'inspect');
  const wt = useSlice(() => (big ? spec('attention_weights', `0,${sel.head},${sel.pos},:`) : null));
  const vs = useSlice(() => (big ? spec('v_attended', `0,${sel.head},:,:`) : null));
  const labels = $derived(keyLabels(s));
  const keys = $derived(Array.from({ length: g.keyLen }, (_, j) => j).filter((j) => allowed(j, abs)));
  const maxW = $derived(wt.value ? Math.max(...keys.map((j) => wt.value!.data[j])) : 1);
  const vRange = $derived(vs.value ? absRange(vs.value.data) : 1);
  const rowH = $derived(Math.max(6, Math.min(18, (h - 60) / Math.max(1, keys.length))));
  const stripW = $derived(w - 238);
</script>

{#if !big}
  <div class="mini">
    <div class="nr" title="the weighted sum Σ a·v is not retained by this capture; open the block to see the captured weights and values">Σ a·v<br />not retained</div>
  </div>
{:else}
  <div class="av">
    <div class="rows" class:dim={sel.hoverKey != null && keys.includes(sel.hoverKey)} style:--rh="{rowH}px">
      {#each keys as j}
        {@const a = wt.value?.data[j] ?? 0}
        <div class="r" class:pinned={sel.key === j} class:hover={sel.hoverKey === j}
             onmouseenter={() => (sel.hoverKey = j)} onmouseleave={() => (sel.hoverKey = null)}
             onclick={() => (sel.key = sel.key === j ? null : j)} role="button" tabindex="-1" onkeydown={() => {}}>
          <span class="tok">{labels[j]}</span>
          <span class="pos">{j}</span>
          <span class="wbar"><i style:width="{a * 100}%" style:background={sequential(ui.theme, Math.max(a, 0.05))}></i></span>
          <span class="wv">{wt.value ? short(a, 3) : ''}</span>
          <span class="strip" style:opacity={0.18 + 0.82 * Math.sqrt(a / maxW)}>
            {#if vs.value}
              <VectorGrid data={vs.value.data.subarray(j * hd, (j + 1) * hd)} cols={hd} width={stripW} maxCell={stripW / hd} cellH={rowH - 4} range={vRange}
                onhover={(d) => { readout.current = d == null ? null : { where: `${sel.phase} · layer ${sel.layer} · v_attended[0, ${sel.head}, ${j}, ${d}] · weight a = ${f32(a)}`, value: f32(vs.value!.data[j * hd + d]) }; }} />
            {/if}
          </span>
        </div>
      {/each}
    </div>
    <div class="sum">
      <span class="op">Σ<sub>j</sub> a<sub>j</sub> · ṽ<sub>j</sub> = o<sub>{abs}</sub><sup>(h{sel.head})</sup></span>
      <span class="ghost" style:width="{stripW}px">not retained by this capture — goes straight into W<sub>o</sub></span>
    </div>
  </div>
{/if}

<style>
  .mini { display: flex; flex-direction: column; justify-content: center; gap: 8px; height: 100%; }
  .nr { border: 1px dashed var(--line-2); border-radius: var(--r-control); padding: 4px 0; font: var(--fs-11)/16px var(--sans); color: var(--fg-3); text-align: center; }
  .av { display: flex; flex-direction: column; gap: 12px; }
  .rows { display: flex; flex-direction: column; }
  .r { display: grid; grid-template-columns: 72px 26px 60px 48px 1fr; align-items: center; gap: 8px; height: var(--rh); cursor: pointer; border-radius: var(--r-4); transition: background-color var(--dur-fast) var(--ease), opacity var(--dur-fast) var(--ease); }
  .r.hover, .r.pinned { background: var(--hover); }
  /* hover: the row under the pointer stays full, the others step back */
  .rows.dim .r:not(.hover):not(.pinned) { opacity: 0.4; }
  .r.pinned { box-shadow: inset 2px 0 var(--sel); }
  .tok { font: var(--fs-11) var(--mono); color: var(--fg-2); white-space: pre; overflow: hidden; text-overflow: ellipsis; text-align: right; }
  .pos { font: var(--fs-11) var(--mono); color: var(--fg-3); }
  .wbar { height: 6px; background: var(--bg-2); overflow: hidden; border-radius: var(--r-full); }
  .wbar i { display: block; height: 100%; }
  .r.hover .tok, .r.hover .wv { color: var(--ink); }
  .wv { font: 500 var(--fs-11) var(--mono); color: var(--fg-2); font-variant-numeric: tabular-nums; text-align: right; }
  .sum { display: grid; grid-template-columns: 238px 1fr; align-items: center; border-top: 1px solid var(--line-1); padding-top: 8px; }
  .op { font: 500 var(--fs-13)/20px var(--math); color: var(--fg-1); text-align: right; padding-right: 12px; }
  .ghost { height: 24px; border: 1px dashed var(--line-2); border-radius: var(--r-control); font: var(--fs-12) var(--sans); color: var(--fg-3); display: flex; align-items: center; padding: 0 8px; box-sizing: border-box; }
</style>
