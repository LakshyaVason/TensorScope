<script lang="ts">
  // Floating player: step, play, and a layer ruler you drag, throw or tap. Head, speed and
  // motion sit in the popover. Only the layer the ruler lands on is written to `sel`.
  import { onMount, untrack } from 'svelte';
  import { data, sel, ui } from '../lib/state.svelte';
  import { kvHeadFor } from '../lib/math';
  import { DRAG_PX, band, glideAt, glideTo, mapS, mapX, release, tapLayer, unband, type Glide } from '../lib/ruler';
  import Icon from './ui/Icon.svelte';
  import IconButton from './ui/IconButton.svelte';
  import Popover from './ui/Popover.svelte';
  import Select from './ui/Select.svelte';
  import Switch from './ui/Switch.svelte';

  let { opLabel, step, setHead }: { opLabel: string; step: (d: number) => void; setHead: (h: number) => void } = $props();
  const D = $derived(data.summary!.dims);
  const max = $derived(D.layers - 1);

  const RW = 264, CX = RW / 2, SLOW = 4; // layers/s: below this a drag loads the layer it is on
  const now = () => performance.now() / 1000;
  let c = $state(sel.layer), v = $state(0), held = $state(false);
  let glide: Glide | null = null, raf = 0;
  let drag: { id: number; x0: number; raw0: number; moved: number; at: number } | null = null;
  let samples: { t: number; c: number }[] = [];

  const shown = $derived(Math.max(0, Math.min(max, Math.round(c))));
  const near = $derived(Array.from({ length: max + 1 }, (_, n) => n).filter((n) => Math.abs(n - c) < 5.2));
  const ticks = $derived.by(() => {
    const out: { x: number; h: number; o: number }[] = [];
    for (let k = Math.ceil((c - 5.2) * 5); k <= (c + 5.2) * 5; k++) {
      if (k < 0 || k > max * 5) continue;
      const d = k / 5 - c, major = k % 5 === 0;
      out.push({ x: CX + mapX(d), h: (major ? 5 : 3) + 5 * Math.exp((-d * d) / 1.4), o: (major ? 0.75 : 0.35) * (1 - Math.min(1, Math.abs(d) / 6) * 0.6) });
    }
    return out;
  });
  const sp = $derived(Math.min(Math.abs(v), 14));

  /** Speed over the last 0.1 s of the drag; 0 once the pointer rests. */
  function dragSpeed(t: number) {
    samples = samples.filter((s) => s.t >= t - 0.1);
    const s0 = samples[0];
    return s0 && t - s0.t > 0.008 ? (c - s0.c) / (t - s0.t) : 0;
  }
  function frame() {
    raf = 0;
    const t = now();
    if (drag) {
      v = ui.motion ? dragSpeed(t) : 0;
      if (Math.abs(dragSpeed(t)) < SLOW && shown !== sel.layer) sel.layer = shown;
    } else if (glide) {
      const g = glideAt(glide, t);
      c = g.c; v = g.v;
      if (g.done) glide = null;
    }
    if (drag || glide) raf = requestAnimationFrame(frame);
  }
  const run = () => { if (!raf) raf = requestAnimationFrame(frame); };

  function go(n: number) {
    const target = Math.max(0, Math.min(max, n));
    if (ui.motion) { glide = glideTo(now(), c, v, target); run(); } else { glide = null; c = target; v = 0; }
    sel.layer = target;
  }
  // Layer changed elsewhere (keyboard, playback, another run): follow it.
  $effect(() => {
    const l = sel.layer;
    void max;
    untrack(() => { if (!drag && (glide ? glide.target : c) !== l) go(l); });
  });

  function down(e: PointerEvent) {
    if (e.button !== 0 || drag) return;
    glide = null;
    drag = { id: e.pointerId, x0: e.clientX, raw0: unband(c, max), moved: 0, at: now() };
    samples = [{ t: now(), c }];
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    held = true;
    run();
  }
  function moveTo(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x0;
    drag.moved = Math.max(drag.moved, Math.abs(dx));
    c = band(drag.raw0 - dx / DRAG_PX, max);
    samples.push({ t: now(), c });
  }
  function up(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    const t = now(), tap = e.type === 'pointerup' && drag.moved < 6 && t - drag.at < 0.5;
    const speed = dragSpeed(t);
    drag = null; held = false; v = 0;
    if (tap) return go(tapLayer(e.clientX - (e.currentTarget as Element).getBoundingClientRect().left - CX, c, max));
    if (!ui.motion) return go(shown);
    glide = release(t, c, speed, max);
    sel.layer = glide.target;
    run();
  }
  function key(e: KeyboardEvent) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const to: Record<string, number> = {
      ArrowRight: sel.layer + 1, ArrowUp: sel.layer + 1, ArrowLeft: sel.layer - 1, ArrowDown: sel.layer - 1,
      PageUp: sel.layer + 5, PageDown: sel.layer - 5, Home: 0, End: max,
    };
    if (!(e.key in to)) return;
    e.preventDefault(); e.stopPropagation(); // the app's own arrow shortcuts mean something else
    if (!drag) go(to[e.key]);
  }

  let root: HTMLDivElement;
  let open = $state(false);
  onMount(() => () => cancelAnimationFrame(raf));
</script>

<svelte:window
  onpointerdown={(e) => { if (open && !root.contains(e.target as Node)) open = false; }}
  onkeydowncapture={(e) => { if (open && e.key === 'Escape') { open = false; e.stopPropagation(); } }} />

<div class="dock" bind:this={root} role="group" aria-label="Playback and layer">
  <IconButton icon="chevron-left" label="Previous step" tip="top" onclick={() => step(-1)} />
  <button type="button" class="play" aria-label={ui.playing ? 'Pause' : 'Play'} onclick={() => (ui.playing = !ui.playing)}>
    <Icon name={ui.playing ? 'pause' : 'play'} />
  </button>
  <IconButton icon="chevron-right" label="Next step" tip="top" onclick={() => step(1)} />
  <span class="op" aria-live="polite">{opLabel}</span>
  <span class="rule"></span>
  <span class="cap">Layer</span>
  <div class="ruler" class:held style:width="{RW}px" role="slider" tabindex="0" aria-label="Layer" aria-valuemin="0" aria-valuemax={max} aria-valuenow={sel.layer}
       aria-valuetext="Layer {sel.layer} of 0 to {max}" onpointerdown={down} onpointermove={moveTo} onpointerup={up} onpointercancel={up} onkeydown={key}>
    <span class="lens" style:width="{40 + sp * 1.6}px" style:transform="translateX(calc(-50% - {Math.max(-14, Math.min(14, v)) * 0.4}px))"></span>
    <div class="strip" aria-hidden="true">
      {#each near as n (n)}
        {@const d = n - c}
        {@const w = Math.exp((-d * d) / 0.3)}
        <span class="n" class:under={w > 0.5} style:opacity={w > 0.5 ? 1 : 0.9 - 0.13 * Math.abs(d)}
              style:transform="translateX({CX + mapX(d) - 16}px) scale({mapS(d) * (1 + sp * 0.015)}, {mapS(d)})"
              style:filter={sp > 3 ? `blur(${Math.min(2, sp * 0.12) * (1 - w * 0.5)}px)` : 'none'}>{n}</span>
      {/each}
      <svg width={RW} height="12">
        {#each ticks as t}<rect x={t.x - 0.5} y={12 - t.h} width="1" height={t.h} opacity={t.o} />{/each}
        <rect class="here" x={CX - 1} y="0" width="2" height="12" rx="1" />
      </svg>
    </div>
  </div>
  <span class="rule"></span>
  <Popover id="dock-pop" bind:open placement="top-end">
    {#snippet trigger()}
      <button type="button" class="more" aria-expanded={open} aria-controls="dock-pop" aria-label="Head, speed and motion" onclick={() => (open = !open)}>
        <span>Head {sel.head}</span><Icon name="sliders" />
      </button>
    {/snippet}
    <div class="menu">
      <label for="dock-head">Head</label>
      <Select id="dock-head" value={sel.head} onchange={(e) => setHead(+(e.target as HTMLSelectElement).value)}>
        {#each Array(D.heads) as _, h}<option value={h}>{h} · kv {kvHeadFor(h, D.heads, D.kv_heads)}</option>{/each}
      </Select>
      <label for="dock-speed">Speed</label>
      <Select id="dock-speed" bind:value={ui.speed}>
        <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
      </Select>
      <span>Motion</span>
      <Switch bind:checked={ui.motion} aria-label="Motion" />
    </div>
  </Popover>
</div>

<style>
  .dock { position: absolute; left: 50%; bottom: 16px; transform: translateX(-50%); z-index: 20; display: flex; align-items: center; gap: 4px; height: 56px; padding: 0 12px;
    background: var(--panel); border-radius: 20px; box-shadow: var(--panel-edge), var(--shadow-4); color: var(--ink); white-space: nowrap; user-select: none; -webkit-user-select: none; }
  .play { display: inline-grid; place-items: center; width: 36px; height: 36px; padding: 0; border: 0; border-radius: 50%; cursor: pointer; background: var(--cap); color: var(--cap-ink); box-shadow: var(--cap-shadow);
    transition: transform var(--dur-fast) var(--ease); }
  .play:active { transform: scale(0.95); }
  .op { min-width: 84px; padding-left: 8px; font: 500 var(--fs-13) var(--sans); }
  .rule { width: 1px; height: 28px; margin: 0 8px; background: var(--line-2); }
  .cap { font: var(--fs-12) var(--sans); color: var(--fg-3); }

  .ruler { position: relative; height: 48px; cursor: grab; touch-action: none; border-radius: var(--r-control); }
  .ruler.held { cursor: grabbing; }
  .ruler:focus-visible { outline: none; }
  .ruler:focus-visible .lens { outline: var(--focus-ring-size) solid var(--focus-ring-color); outline-offset: 2px; }
  .strip { position: absolute; inset: 0; overflow: hidden; -webkit-mask-image: linear-gradient(90deg, transparent, #000 24%, #000 76%, transparent); mask-image: linear-gradient(90deg, transparent, #000 24%, #000 76%, transparent); }
  .lens { position: absolute; left: 50%; top: 3px; height: 28px; border-radius: 14px; background: var(--cap); box-shadow: var(--cap-shadow); }
  .n { position: absolute; left: 0; top: 3px; width: 32px; text-align: center; font: 500 var(--fs-12)/28px var(--mono); font-variant-numeric: tabular-nums; color: var(--fg-2); }
  .n.under { color: var(--cap-ink); }
  .strip svg { position: absolute; left: 0; bottom: 2px; display: block; fill: var(--ink); }
  .here { fill: var(--sel); }

  .more { display: inline-flex; align-items: center; gap: 8px; height: 32px; padding: 0 8px; border: 0; border-radius: var(--r-control); cursor: pointer; background: transparent;
    font: var(--fs-13) var(--sans); font-variant-numeric: tabular-nums; transition: background-color var(--dur-fast) var(--ease); }
  .more:hover, .more[aria-expanded='true'] { background: var(--hover); }
  .menu { display: grid; grid-template-columns: auto 1fr; align-items: center; gap: 8px 24px; font: var(--fs-13) var(--sans); color: var(--fg-2); }
</style>
