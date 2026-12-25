# TensorScope Explainer — design notes

Status, 2026-12-25: the layer view (B1) is done and in its fourth design, described under
[What exists](#what-exists-v4-dec-2026). The final stages (B2) and embedding in the desktop
app (B4) are not started.

## Vision

Follow **one token position** through a real forward pass of a locally running model, one
operation at a time. A first-year engineering student should be able to say what happened
to that token; a researcher should be able to check every number behind the explanation.
Both use the same screen. Every number shown is a stored tensor from the run, or is
labelled as computed by TensorScope.

The centre of the screen is the computation itself: the prompt's tokens on one row, with the
current step drawn above them. For attention that means arcs from the chosen token to the
tokens it reads. It is deliberately not a dashboard of charts and panels.

## Architecture

```
explainer_server.py   stdlib HTTP server on 127.0.0.1, read-only (SQLite mode=ro)
  └─ TensorScope.RunDatabase.load()  → RunCapture.validate() gates every run shown
explainer/            Svelte 5 + TypeScript + Vite, built once to explainer/dist
  src/lib/            pure maths, layout, API client, selection state
  src/components/     Stage, LayerMap, Dock, Landing, one component per step's detail view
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
- **Laziness:** the browser fetches only the slices the current step needs. Slices are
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
(stable step id or null), `level` (`overview`|`focus`|`inspect`), `key` (pinned key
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
| `tokens` | Tokenization | `prompt_token_ids`, `prompt_tokens` (tokenizer) | T | the token on the row | observed |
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

**Verification coverage, behind the header's Verified badge:** the prefill logits were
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

## What exists (v4, Dec 2026)

- **Stage** (`components/Stage.svelte`): one fixed row with the run's real tokens, chat
  template included and quieter, then the first generated token. Repeated words are separate
  positions. Long labels tilt; when there is no room for all of them, the chosen, hovered,
  pinned and strongest tokens keep theirs.
- **Arcs** (`strokeRow` in `lib/landing.ts`): one per captured value, from the chosen token to
  each earlier one. Opacity and width are proportional to the value's size, scaled to the
  largest on another token, as the caption says. The token's value on itself is printed
  beside it.

  | Step | Arcs |
  |---|---|
  | Overview, Softmax | `attention_weights` row of the selected head, cyan |
  | Scores | `attention_scores` row, rose above zero and blue below; later tokens hatched as masked |
  | Heads | every head's `attention_weights` row faint, the selected head on top, one scale for all |
  | A·V | the Softmax arcs in the V colour, over one column per key: its captured `v_attended` vector, four numbers per row, fainter where its weight is small. The sum is an empty outline marked "not captured" |
  | Other steps | none: the captured vector rises from the chosen token; Add and MLP are dashed and show no numbers |

- **Detail**: *Arcs*, *Arcs + numbers* and *Inspect* on the arc steps (*Arcs* and *Inspect*
  on A·V); *Vectors* and *Inspect* on the others. Embedding; RMSNorm in/out with derived RMS; raw Q/K/V folded per head with
  the selected head and its KV head outlined; raw vs post-RoPE per head with a bit-identical
  check showing V is not rotated; score and softmax rows; the full T×T matrix with linked
  hover and pin; A·V with real V rows shaded by weight and the sum as an empty outline; all
  heads × keys plus `attention_output`; residual add and MLP as conceptual steps.
- **Layer map** (`components/LayerMap.svelte`): the 11 steps on a line, with the residual stream
  as a bypass around attention and around the MLP. Conceptual steps are dashed, and tensor
  shapes appear on hover.
- **Dock** (`components/Dock.svelte`, physics in `lib/ruler.ts`): step back, play, step forward,
  and a layer ruler to drag, throw or tap. A throw loads only the layer it lands on. Head,
  speed and motion sit in its menu.
- **Playback** walks the steps in order, then moves to the next layer and stops after the last.
- **Readout bar**: the exact value under the pointer, as the shortest float32-exact decimal.
- **Keyboard**: ← → step, ↑ ↓ layer, [ ] head, I inspect, Esc back or unpin, Space play. On the
  token row, ← → move the token; on the ruler, the arrows move the layer.
- **Intro** (`components/Landing.svelte`): the run's tokens with arcs from captured
  `attention_weights` rows (head 0), stepping through the layers. Shown once per session,
  `?intro=1|0` overrides, Skip intro persists.
- **Look**: graphite, dark by default with a light version. The structure and the primitives in
  `src/components/ui/` come from Figma's Simple Design System (github.com/figma/sds), with
  its `--sds-*` tokens re-valued in `src/app.css` and its Feather icons in `src/lib/icons.ts`.
  Geist and Geist Mono are bundled in `public/fonts/` (OFL), so nothing loads from the
  network.
- Every animation stops under `prefers-reduced-motion` or the Motion switch
  (`[data-motion=off]` on `<html>`).

## Limitations

- Not built yet: final norm, logits, next-token and temperature stages, later-token
  telemetry, presentation mode, create-run flow, prompt-edit pending state, Qt embedding.
- Matrices larger than the panel are sampled per row and column. The index mapping is
  kept and the hover readout gives the exact source cell, but there is no zoom or pan yet.
- The first request after the server starts takes a few seconds, because it imports
  torch for the meta-device architecture probe. The probe runs under a lock: concurrent
  first requests once raced the `transformers` import, and the cached failure left every
  token without its text until the server restarted.
