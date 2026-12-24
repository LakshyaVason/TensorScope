<script lang="ts">
  // Arrival screen. The background draws this run's real prompt tokens and the CAPTURED
  // attention weights of head 0 (one row per layer, fetched as slices); nothing is computed.
  import { onMount } from 'svelte';
  import { getSlice } from '../lib/api';
  import { sequential } from '../lib/color';
  import { arcControl, nearest, tokenPoints, weightStyle, type Pt } from '../lib/landing';
  import { data, sel, ui, visible } from '../lib/state.svelte';
  import Button from './ui/Button.svelte';
  import Icon from './ui/Icon.svelte';

  const HEAD = 0, STEP_MS = 1600, FADE_MS = 600, HIT = 64;

  let root: HTMLDivElement;
  let canvas: HTMLCanvasElement;
  let leaving = $state(false);
  let capLayer = $state(0);
  let capQuery = $state(-1);

  const s = $derived(data.summary);
  // Null token text is shown as its id: still the real token, never a guess.
  const labels = $derived(s ? s.prompt_tokens.map((t) => (t.text == null ? `#${t.id}` : visible(t.text))) : []);
  const model = $derived(s ? String(s.verification.model ?? 'the model') : '');
  const query = $derived(sel.phase === 'prefill' ? sel.pos : labels.length - 1);
  const shown = $derived(capQuery >= 0 ? capQuery : query);

  const reduced = typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const animate = $derived(ui.motion && !reduced);

  // ---- captured rows, cached here and in lib/api ----
  const rows = new Map<string, Float32Array>();
  const pending = new Set<string>();
  function row(L: number, q: number): Float32Array | undefined {
    const k = `${L}:${q}`;
    if (!rows.has(k) && !pending.has(k) && sel.run) {
      pending.add(k);
      getSlice({ run: sel.run, phase: 'prefill', layer: L, name: 'attention_weights', sel: `0,${HEAD},${q},:` })
        .then((sl) => { rows.set(k, sl.data); kick(); }, () => {})
        .finally(() => pending.delete(k));
    }
    return rows.get(k);
  }

  // ---- frame state (plain vars: the loop reads them, nothing reacts to them) ----
  let w = 0, h = 0, pts: Pt[] = [];
  let layer = 0, prev = -1, fadeAt = 0, stepAt = 0;
  let px = 0, py = 0, tx = 0, ty = 0; // parallax current / target
  let pointer: Pt | null = null, hover = -1, hoverAt = 0;
  let raf = 0;

  function layout() {
    const n = labels.length;
    const x0 = Math.max(w * 0.46, 600), x1 = w - 72;
    pts = n ? tokenPoints(n, x0, x1, h * 0.74, h * 0.04) : [];
  }

  function draw(now: number) {
    const ctx = canvas?.getContext('2d');
    if (!ctx) return;
    const cs = getComputedStyle(document.documentElement);
    const ink = cs.getPropertyValue('--ink').trim(), muted = cs.getPropertyValue('--fg-3').trim(), selC = cs.getPropertyValue('--sel').trim();
    const arc = sequential(ui.theme, 1);
    const dpr = devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (animate) { px += (tx - px) * 0.08; py += (ty - py) * 0.08; }

    // SDS dot grid; drifts only while the run loads (the one purely decorative motion).
    const drift = animate && !s ? (now / 250) % 16 : 0;
    ctx.fillStyle = ink;
    ctx.globalAlpha = ui.theme === 'dark' ? 0.07 : 0.1;
    for (let y = ((drift + py * 0.5) % 16) - 16; y < h; y += 16)
      for (let x = ((drift + px * 0.5) % 16) - 16; x < w; x += 16) ctx.fillRect(x, y, 1.25, 1.25);
    ctx.globalAlpha = 1;
    if (!s || !pts.length) return;

    // Cycle layers; advance only once the next row has arrived.
    const L = s.dims.layers;
    if (animate && now - stepAt > STEP_MS && row((layer + 1) % L, query)) {
      prev = layer; layer = (layer + 1) % L; fadeAt = now; stepAt = now; capLayer = layer;
    }
    const t = animate && prev >= 0 ? Math.min(1, (now - fadeAt) / FADE_MS) : 1;

    ctx.save();
    ctx.translate(px, py);
    const strokeRow = (r: Float32Array | undefined, q: number, color: string, mul: number) => {
      if (!r || mul <= 0) return;
      let max = 0;
      r.forEach((v, j) => { if (j !== q && Number.isFinite(v) && v > max) max = v; });
      ctx.strokeStyle = color;
      for (let j = 0; j < pts.length && j < r.length; j++) {
        if (j === q) continue;
        const st = weightStyle(r[j], max);
        if (!st.alpha) continue;
        const a = pts[q], b = pts[j], c = arcControl(a, b, h * 0.5);
        ctx.globalAlpha = st.alpha * mul;
        ctx.lineWidth = st.width;
        ctx.beginPath(); ctx.moveTo(a.x, a.y - 10); ctx.quadraticCurveTo(c.x, c.y, b.x, b.y - 10); ctx.stroke();
      }
    };
    // Hovered token: fetch its row after a short dwell (throttle), draw it in ink, fade the rest.
    const hr = hover >= 0 && now - hoverAt > 80 ? row(layer, hover) : undefined;
    const bgMul = hr ? 0.15 : 1;
    if (t < 1 && prev >= 0) strokeRow(row(prev, query), query, arc, (1 - t) * bgMul);
    strokeRow(row(layer, query), query, arc, t * bgMul);
    if (hr) strokeRow(hr, hover, ink, 1);
    const cq = hr ? hover : -1;
    if (cq !== capQuery) capQuery = cq;
    ctx.globalAlpha = 1;

    // Tokens: muted, the selection in amber, the hovered one in ink.
    const step = pts.length > 1 ? pts[1].x - pts[0].x : 999;
    ctx.font = '12px "Roboto Mono", Consolas, monospace';
    const widest = Math.max(...labels.map((l) => ctx.measureText(l).width));
    const tilt = widest > step - 8;
    ctx.textAlign = tilt ? 'right' : 'center';
    ctx.textBaseline = 'top';
    labels.forEach((lab, i) => {
      const p = pts[i], on = i === hover, isQ = i === query;
      ctx.fillStyle = isQ ? selC : on ? ink : muted;
      ctx.globalAlpha = isQ || on ? 1 : 0.85;
      ctx.beginPath(); ctx.arc(p.x, p.y - 4, isQ || on ? 3 : 2, 0, Math.PI * 2); ctx.fill();
      ctx.font = `${isQ || on ? 600 : 400} 12px "Roboto Mono", Consolas, monospace`;
      ctx.save();
      ctx.translate(p.x, p.y + 6);
      if (tilt) ctx.rotate(-Math.PI / 4);
      ctx.fillText(lab, tilt ? 4 : 0, 0);
      ctx.restore();
    });
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  function loop(now: number) {
    draw(now);
    raf = animate && !document.hidden ? requestAnimationFrame(loop) : 0;
  }
  /** Draw now if no loop is running (motion off, or a new row arrived while paused). */
  function kick() {
    if (!raf && canvas) raf = requestAnimationFrame(loop);
  }

  // Restart the loop / redraw whenever the inputs that change the picture change.
  $effect(() => {
    void animate; void labels; void ui.theme; void query;
    if (s) { if (!animate) { layer = 0; prev = -1; capLayer = 0; } row(0, query); }
    layout();
    kick();
  });

  function onMove(e: PointerEvent) {
    if (!w) return;
    tx = -((e.clientX / w) * 2 - 1) * 8;
    ty = -((e.clientY / h) * 2 - 1) * 8;
    pointer = { x: e.clientX - px, y: e.clientY - py };
    const i = nearest(pts, pointer, HIT);
    if (i !== hover) { hover = i; hoverAt = performance.now(); if (i < 0) capQuery = -1; setTimeout(kick, 90); }
    canvas.style.cursor = i >= 0 ? 'pointer' : '';
    kick();
  }

  function skip() {
    try { localStorage.setItem('ts-intro-off', '1'); } catch { /* storage may be blocked */ }
    enter();
  }
  function enter() {
    if (leaving) return;
    leaving = true;
    try { sessionStorage.setItem('ts-intro-seen', '1'); } catch { /* storage may be blocked */ }
    setTimeout(() => (ui.intro = false), animate ? 240 : 0);
  }
  function onClick(e: MouseEvent) {
    const i = nearest(pts, { x: e.clientX - px, y: e.clientY - py }, HIT);
    if (i < 0) return;
    if (sel.phase === 'prefill') sel.pos = i;
    enter();
  }
  // Capture phase so the app's shortcuts don't act on the figure behind the landing.
  function onKey(e: KeyboardEvent) {
    if (e.key === 'Tab') {
      const f = [...root.querySelectorAll<HTMLElement>('button')];
      if (!f.length) return;
      const i = f.indexOf(document.activeElement as HTMLElement);
      e.preventDefault();
      f[(i + (e.shiftKey ? -1 : 1) + f.length) % f.length].focus();
      return;
    }
    e.stopPropagation();
    if (e.key === 'Enter' || e.key === 'Escape') { e.preventDefault(); enter(); }
  }

  onMount(() => {
    const ro = new ResizeObserver(() => {
      const dpr = devicePixelRatio || 1;
      w = root.clientWidth; h = root.clientHeight;
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      layout();
      kick();
    });
    ro.observe(root);
    const vis = () => { if (!document.hidden) kick(); };
    document.addEventListener('visibilitychange', vis);
    document.fonts?.ready.then(kick);
    root.focus();
    return () => { ro.disconnect(); document.removeEventListener('visibilitychange', vis); cancelAnimationFrame(raf); raf = 0; };
  });
</script>

<svelte:window onkeydowncapture={onKey} onpointermove={onMove} />

<div class={['landing', leaving && 'leaving']} bind:this={root} role="dialog" aria-modal="true" aria-labelledby="landing-title" tabindex="-1">
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions (pointer shortcut; Enter/Esc and the buttons cover keyboards) -->
  <canvas bind:this={canvas} aria-hidden="true" onclick={onClick}></canvas>
  <div class="hero">
    <p class="eyebrow">TensorScope</p>
    <h1 id="landing-title">Follow one token through a real forward pass</h1>
    {#if s}
      <p class="lede">Every number here is a tensor <span class="mono">{model}</span> actually produced while reading this prompt, captured across its {s.dims.layers} decoder layers. Nothing is simulated.</p>
    {:else}
      <p class="lede">Every number here is a tensor a real language model actually produced, captured from its forward pass. Nothing is simulated.</p>
    {/if}
    <div class="actions">
      <Button variant="primary" size="medium" onclick={enter}>Open the figure <Icon name="arrow-right" /></Button>
      <Button variant="subtle" size="medium" onclick={skip} title="Don't show this again">Skip intro</Button>
    </div>
    {#if s}<p class="hint">Hover a token to see where it attends. Click one to start there.</p>{/if}
  </div>
  <p class="caption" aria-live="polite">
    {#if s && labels.length}
      layer {capLayer} · head {HEAD} · query “{labels[shown]}” — captured attention weights, scaled to the largest on another token
    {:else}
      Loading the run…
    {/if}
  </p>
</div>

<style>
  .landing { position: fixed; inset: 0; z-index: 100; background: var(--paper); overflow: hidden; outline: none;
    transition: opacity var(--dur-slow) var(--ease), transform var(--dur-slow) var(--ease); }
  .landing.leaving { opacity: 0; transform: scale(1.02); pointer-events: none; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }

  .hero { position: absolute; left: clamp(48px, 7vw, 160px); top: 50%; transform: translateY(-58%); max-width: min(520px, 40vw); pointer-events: none; }
  .hero > * { pointer-events: auto; animation: rise var(--dur-slow) var(--ease) both; }
  .hero > :nth-child(2) { animation-delay: 40ms; }
  .hero > :nth-child(3) { animation-delay: 80ms; }
  .hero > :nth-child(4) { animation-delay: 120ms; }
  .hero > :nth-child(5) { animation-delay: 160ms; }
  @keyframes rise { from { opacity: 0; transform: translateY(8px); } }

  .eyebrow { margin: 0 0 16px; font: var(--sds-font-body-small-strong); color: var(--fg-3); }
  h1 { margin: 0; font: 600 clamp(40px, 4.4vw, 72px)/1.1 var(--sans); letter-spacing: -0.03em; color: var(--ink); }
  .lede { margin: 24px 0 0; font: var(--sds-font-body-base); font-size: var(--fs-16); line-height: 1.5; color: var(--fg-2); }
  .mono { font-family: var(--mono); font-size: 0.92em; color: var(--ink); }
  .actions { display: flex; gap: 12px; margin-top: 32px; }
  .hint { margin: 16px 0 0; font: var(--sds-font-body-small); color: var(--fg-3); }
  .caption { position: absolute; right: 72px; bottom: 32px; margin: 0; font: var(--fs-12) var(--mono); color: var(--fg-3); white-space: nowrap; }
</style>
