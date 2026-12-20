<script lang="ts">
  // Raw head vectors next to the tensors that actually enter QKᵀ (after QK-norm where the
  // architecture has it, after RoPE, kv heads expanded). V is shown to pass unrotated.
  import VectorGrid from './VectorGrid.svelte';
  import { useSlice } from '../lib/use.svelte';
  import { data, queryAbs, readout, sel } from '../lib/state.svelte';
  import { spec } from '../lib/view';
  import { f32, kvHeadFor } from '../lib/math';
  import type { Slice } from '../lib/api';

  let { level, w, h }: { level: string; w: number; h: number } = $props();
  const s = $derived(data.summary!);
  const D = $derived(s.dims);
  const big = $derived(level === 'focus' || level === 'inspect');
  const kv = $derived(kvHeadFor(sel.head, D.heads, D.kv_heads));
  const hd = $derived(D.head_dim);
  const abs = $derived(queryAbs(s));
  const qa = useSlice(() => spec('q_attended', `0,${sel.head},${sel.pos},:`));
  const qr = useSlice(() => (big ? spec('q', `0,${sel.pos},${sel.head * hd}:${(sel.head + 1) * hd}`) : null));
  const kr = useSlice(() => (big ? spec('k', `0,${sel.pos},${kv * hd}:${(kv + 1) * hd}`) : null));
  const ka = useSlice(() => spec('k_attended', `0,${sel.head},${abs},:`));
  const vr = useSlice(() => (big ? spec('v', `0,${sel.pos},${kv * hd}:${(kv + 1) * hd}`) : null));
  const va = useSlice(() => spec('v_attended', `0,${sel.head},${abs},:`));
  // DERIVED check: repeat_kv copies V, RoPE never touches it, so the two must be identical.
  const vSame = $derived(vr.value && va.value ? vr.value.data.every((x, i) => Object.is(x, va.value!.data[i])) : null);

  function hover(sl: Slice | null, d: number | null, label: string, offset = 0) {
    if (!sl || d == null) { readout.current = null; return; }
    const sp = sl.spec, parts = sp.sel.split(',');
    const idx = parts.length === 3 ? `0, ${parts[1]}, ${offset + d}` : `0, ${parts[1]}, ${parts[2]}, ${d}`;
    readout.current = { where: `${sp.phase} · layer ${sp.layer} · ${sp.name}[${idx}]`, value: f32(sl.data[d]), note: label };
  }
  const colW = $derived((w - 120) / 2);
  const cell = $derived(Math.max(1, Math.min(colW / (hd / 4), level === 'inspect' ? 9 : 6)));
  const qkNorm = $derived(s.architecture.available ? s.architecture.qk_norm : null);
</script>

{#if !big}
  <div class="mini">
    {#each [[qa, 'var(--q)'], [ka, 'var(--k)'], [va, 'var(--v)']] as [sl, col]}
      <VectorGrid data={(sl as any).value?.data ?? null} cols={Math.min(hd, 64)} width={w} maxCell={2} accent={col as string} />
    {/each}
  </div>
{:else}
  <div class="rope">
    <div class="hdr"><span>raw projection</span><span class="mid">{qkNorm === true ? 'QK-norm → RoPE' : qkNorm === false ? 'RoPE' : 'RoPE (QK-norm: architecture detail unavailable)'}</span><span>enters QKᵀ</span></div>
    {#each [['q', qr, qa, 'var(--q)', `query head h${sel.head}`, sel.head * hd], ['k', kr, ka, 'var(--k)', `kv head kv${kv} → expanded for h${sel.head}`, kv * hd], ['v', vr, va, 'var(--v)', `kv head kv${kv} — not rotated`, kv * hd]] as [n, raw, att, col, label, off]}
      <div class="row" style:--c={col}>
        <VectorGrid data={(raw as any).value?.data ?? null} cols={hd / 4} width={colW} maxCell={cell} accent={col as string} onhover={(d) => hover((raw as any).value, d, `${n} raw, ${label}`, off as number)} />
        <div class="arrow" class:pass={n === 'v'}>
          <span>{n === 'v' ? 'copy' : 'rotate'}</span>
        </div>
        <VectorGrid data={(att as any).value?.data ?? null} cols={hd / 4} width={colW} maxCell={cell} accent={col as string} onhover={(d) => hover((att as any).value, d, `${n}_attended, ${label}`)} />
      </div>
      <p class="lab" style:--c={col}><b>{(n as string).toUpperCase()}</b> {label}{#if n === 'v' && vSame !== null} · {vSame ? 'bit-identical before and after' : 'differs'} <span class="derived">derived check</span>{/if}</p>
    {/each}
    <p class="foot">{hd} dims each, folded {hd / 4} per row. Key row is absolute position {abs}{sel.phase === 'generated' ? ' (the new token, appended to the cache)' : ''}.</p>
  </div>
{/if}

<style>
  .mini { display: flex; flex-direction: column; justify-content: space-around; align-items: center; height: 100%; }
  .rope { display: flex; flex-direction: column; gap: 4px; }
  .hdr { display: grid; grid-template-columns: 1fr 120px 1fr; font: 11px var(--mono); color: var(--fg-3); }
  .hdr .mid { text-align: center; white-space: nowrap; overflow: visible; justify-self: center; }
  .row { display: grid; grid-template-columns: 1fr 120px 1fr; align-items: center; }
  .arrow { text-align: center; font: 10px var(--mono); color: var(--c); position: relative; }
  .arrow::after { content: ''; display: block; height: 1.5px; background: var(--c); margin: 2px 8px 0; }
  .arrow.pass::after { background: none; border-top: 1.5px dashed var(--c); }
  .lab { margin: 0 0 8px; font: 11px var(--mono); color: var(--fg-2); }
  .lab b { color: var(--c); }
  .foot { margin: 0; font: 11px var(--sans); color: var(--fg-3); }
</style>
