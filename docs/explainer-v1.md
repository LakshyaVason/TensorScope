# TensorScope Explainer — v1 (Phase A + B1)

Status, 2026-12-19: Phase A (this document) and checkpoint B1 (clickable prototype) are
done. B2–B4 and the production migration wait for the owner's review of B1.

## Vision

Follow **one token position** through a real forward pass of a locally running model, one
operation at a time. A first-year engineering student should be able to say what happened
to that token; a researcher should be able to check every number behind the explanation.
Both use the same screen. Every number shown is a stored tensor from the run, or is
labelled as computed by TensorScope.

The centre of the screen is the computation itself: an interactive dataflow diagram of a
decoder layer. Its residual spine carries the token's vector, branches leave it and merge
back, and the layer repeats N times. It is deliberately not a sidebar, a chart and a panel.

## Architecture (prototype)

```
explainer_server.py   stdlib HTTP server on 127.0.0.1, read-only (SQLite mode=ro)
  └─ TensorScope.RunDatabase.load()  → RunCapture.validate() gates every run shown
explainer/            Svelte 5 + TypeScript + Vite, built once to explainer/dist
  src/lib/            pure maths, layout, API client, selection state
  src/components/     Diagram (layout + edges + flow), one component per node family
tensorscope_content.py  EXPLAINER_OPERATIONS: all copy, keyed by stable operation ids
capture_fixture.py    captures a prompt into explainer_runs.sqlite3 with the unchanged ModelCapture
```

- **Why a browser and not Qt WebEngine (yet):** the project venv's PyQt5 has no
  QtWebEngine, and installing it was out of scope for a prototype. The bundle is built with
  `target: chrome87`, which is Qt 5.15 WebEngine's Chromium, so embedding stays possible.
  The embedding test is B4.
- **Transport:** `GET /api/runs/{key}/tensor?phase&layer&name&sel` returns raw
  little-endian float32 bytes plus `X-Shape` / `X-Source-Shape` headers. The selector
  accepts integers and slices only. It is binary because JSON cannot carry the
  `-3.39e38` mask values or guarantee float32 round-trips, and the server refuses any
  dtype other than float32 instead of casting it.
- **Laziness:** the browser fetches only the slices the visible nodes need. Slices are
  cached by URL, which is safe because captures are immutable. A response for a selection
  that has since changed is discarded (`useSlice`), so stale data never overwrites new.
- **Model-agnostic:** layers, hidden width, Q heads, KV heads, head_dim, Q/K widths and
  vocab are all read off the stored arrays. Structure that the arrays cannot reveal
  (QK-norm present, norm class, MLP modules, activation, intermediate size) is read by
  instantiating the model class on the **meta device** from the local HF cache, which
  allocates no weights and makes no network calls. If that fails, the UI says
  "architecture detail unavailable".
- **Capture core:** the server imports `TensorScope` as-is; capture and persistence are
  used unchanged. (The quizlet-mode `LESSON_*` copy has no `LessonView` yet, so the
  Understand journey still runs `LearnView` over the restored `LEARN_STAGES`.)

## Selection state

One `$state` object (`src/lib/state.svelte.ts`) holds: `run`, `phase`
(`prefill`|`generated`), `pos` (query row within the phase), `layer`, `head`, `op`
(stable node id or null), `level` (`overview`|`focus`|`inspect`), `key` (pinned key
position) and `hoverKey`. Every view reads it, and nothing in it can modify stored data.
Future replay or breakpoint sources can drive the same state.

Absolute query position: `abs = key_len − query_len + pos`. In prefill this is `pos`.
In the generated-token pass (`query_len = 1`, `key_len = T + 1`) it is `T`, and keys
`0..T` are all eligible. GQA: `group = heads / kv_heads`, `kv = ⌊h / group⌋`, with both
counts taken from the arrays.

## Operation → data map

Capture sites are in `ModelCapture._install` (`TensorScope.py`). Shapes are for the cat
run (Qwen3-4B, T = 20). Every stored array is float32: bf16 widened losslessly.

| op id | Stage | Stored tensor (capture site) | Shape (prefill / generated) | Relation to selected token | Tier |
|---|---|---|---|---|---|
| `tokens` | Tokenization | `prompt_token_ids`, `prompt_tokens` (tokenizer) | T | the chip | observed |
| `embed` | Embedding | `embedding` (`embed_tokens` hook) | [1,T,2560] / [1,1,2560] | row `pos` | observed |
| `norm` | RMSNorm (layer ℓ) | in: `embedding` (ℓ=0) or `layer_output[ℓ−1]`; out: `normalized_input` (`input_layernorm` hook) | [1,T,2560] | row `pos` | observed; RMS derived; γ not stored |
| `qkv` | Q, K, V projections | `q`/`k`/`v` (`q_proj`/`k_proj`/`v_proj` hooks), **before QK-norm and RoPE** | [1,T,4096] / [1,T,1024] | row `pos`, folded one row per head | observed |
| `rope` | QK-norm → RoPE, GQA expand | `q_attended`, `k_attended`, `v_attended` (inside `CaptureAttention`) | [1,32,T,128]; generated K/V [1,32,T+1,128] | head h, query row `pos`, key row `abs` | observed; post-QK-norm/pre-RoPE not stored |
| `scores` | Scaled dot product + mask | `attention_scores` (`CaptureAttention`) | [1,32,T,T] / [1,32,1,T+1] | `[0,h,pos,:]` | observed |
| `softmax` | Softmax over keys | `attention_weights` | same | `[0,h,pos,:]` | observed |
| `weighted` | A × V | inputs `attention_weights`, `v_attended`; the sum is not stored | — | Σ over allowed keys | inputs observed; result conceptual |
| `heads` | Concatenate heads + W_o | all heads' weight rows; `attention_output` (`o_proj` hook) | [1,T,2560] | row `pos` | observed; the concatenation is conceptual |
| `add_attn` | Residual add | — | — | — | conceptual |
| `mlp` | Gated MLP (gate/up/act/down) | — (module names read on the meta device) | — | — | conceptual |
| `layer_out` | Layer output | `layer_output` (decoder layer hook) | [1,T,2560] | row `pos` | observed |
| `final` (B2) | Final norm + LM head | `final_logits` (prefill, final position only) | [vocab] | only valid when `pos = T−1` | observed; final norm conceptual |
| `next` (B2) | Greedy choice; temperature experiment | `final_logits`, trace step 0; temperature softmax over the full vocab | [151936] | final position only | observed / derived |
| `autoreg` (B2) | Later tokens | `first_generated_token:*` full; steps ≥1 top-10 only | | | observed / unattested |

**Verification coverage, worded as shown in the header tooltip:** the prefill logits were
re-run under stock eager attention and matched bit for bit, and the attention
implementation matched upstream eager on every captured call (both phases). Intermediate
tensors are the actual tensors of the forward pass whose output passed those gates, but
the stored copies are not each independently re-derived. The generated-token pass is
covered by the attention comparison, not by the logits re-run.

## Phase C capture extensions (documented, not implemented)

All of these would be read from the executed path with hooks. None needs a second
implementation of the maths. Approximate memory for Qwen3-4B at T = 256, float32 on host:

| Tensor | Hook | Per layer | 36 layers |
|---|---|---|---|
| A×V concat (o_proj **input**) | `o_proj` forward pre-hook, `args[0]` | T×4096×4 = 4 MiB | 144 MiB |
| Residual after attention | `post_attention_layernorm` pre-hook input | T×2560×4 = 2.5 MiB | 90 MiB |
| Normalized MLP input | `post_attention_layernorm` output | 2.5 MiB | 90 MiB |
| gate / up / act outputs | `mlp.gate_proj`, `mlp.up_proj`, `mlp.act_fn` | 3 × T×9728×4 = 28.5 MiB | 1.0 GiB |
| MLP output | `mlp.down_proj` | 2.5 MiB | 90 MiB |
| Final norm | `model.norm` | — | 2.5 MiB |

The MLP interior dominates, so it should be opt-in, or stored only at the selected
positions. Hooks only `.detach()`, so they do not change the computation, and the logits
gate would prove that on every run.

## B1 prototype — what exists

- Token strip with the real template tokens (special tokens dashed, template tokens muted),
  id and position per chip. Repeated words are separate positions. The first generated
  token is the destination, and a "position T−1 chose …" jump appears when another
  position is selected.
- Diagram with residual spine, branch to RMSNorm, Q/K/V lanes in role colours (V passes
  under the score path), merge through W_o into ⊕, MLP branch, layer output, and a
  36-plate layer stack. Each node shows a glyph of real data in the overview.
- Overview → focus → inspect expands the node in place: a fisheye layout tweens every
  rectangle, and the other nodes compress but stay visible.
- Focus and inspect views: embedding; RMSNorm in/out with derived RMS; raw Q/K/V folded
  per head with the selected head and its KV head outlined; raw vs post-RoPE per head
  with a bit-identical check showing V is not rotated; score row; softmax row morphing
  from scores to weights; full T×T matrix with linked hover and pin; A·V with real V rows
  scaled by weight and the sum drawn as an empty outline; all heads × keys plus
  `attention_output`; residual add and MLP as conceptual nodes.
- Exact readout bar: `[0, h, i, j]` with the shortest float32-exact decimal.
- Guided playback with particles of the real widths along the real edges, through every
  layer. Speed control, motion toggle and `prefers-reduced-motion` are supported.
- Keyboard: ← → operation, ↑ ↓ layer, [ ] head, I inspect, Esc back or unpin, Space play.
- Light (default) and dark themes.

## v3 look (Dec 2026)

- Styling follows Figma's Simple Design System (github.com/figma/sds), ported to Svelte:
  its `--sds-*` tokens live in `src/app.css`, its component CSS became the primitives in
  `src/components/ui/` (Button, IconButton, Select, Slider, Switch, Tabs, Popover,
  Tooltip), and its Feather icons are in `src/lib/icons.ts`. The app's short tokens
  (`--card`, `--ink`, `--fg-*`, `--line-*`, `--sel` …) are aliases onto SDS.
- Inter and Roboto Mono are bundled in `public/fonts/` (OFL), so nothing loads from the
  network.
- Interaction: a cursor spotlight on the diagram, hovered blocks lift and their edges
  flow, edge hover shows the shape, chart bars highlight under the pointer, token chips
  show the captured attention weight from the selected query while Scores/Softmax is open.
- Intro screen (`components/Landing.svelte`, geometry in `lib/landing.ts`): the run's
  tokens with arcs from captured `attention_weights` rows (head 0), stepping through the
  layers; arc strength is scaled to the largest weight on another token, and the caption
  says so. Shown once per session, `?intro=1|0` overrides, Skip intro persists.
- Every animation stops under `prefers-reduced-motion` or the Motion switch
  (`[data-motion=off]` on `<html>`).

## Limitations (B1)

- Not built yet: final norm, logits, next-token and temperature stages, later-token
  telemetry, presentation mode, create-run flow, prompt-edit pending state, Qt embedding.
- Matrices larger than the panel are sampled per row and column. The index mapping is
  kept and the hover readout gives the exact source cell, but there is no zoom or pan yet.
- The layout's frame snaps instead of tweening during transitions.
- The first request after the server starts takes a few seconds, because it imports
  torch for the meta-device architecture probe. The probe runs under a lock: concurrent
  first requests once raced the `transformers` import, and the cached failure left every
  token without its text until the server restarted.
