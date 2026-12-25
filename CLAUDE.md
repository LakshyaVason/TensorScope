# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

TensorScope inspects the *exact* intermediate tensors produced during a real local LLM
forward pass, so a reader can watch an actual model answer an actual prompt. Two front
ends share one capture and persistence core:

- **`TensorScope.py`** — the PyQt5 desktop app. Loads a Hugging Face causal LM
  **in-process**, runs it with a custom eager attention implementation plus forward hooks,
  persists every captured tensor to SQLite, and renders a read-only, three-mode
  "Computation Recap" (Understand, Internals, Raw tensors).
- **`explainer_server.py` + `explainer/`** — a browser explainer (Svelte 5 + Vite) that
  follows one token through a decoder layer, drawing its attention as arcs over the
  prompt. It only *reads* saved runs; see
  [The browser explainer](#the-browser-explainer).
- **`verify_capture.py`** — loads a real model and proves the capture is faithful and
  complete. This is the test suite that matters; the others only cover helpers and
  presentation over already-saved runs.

The design invariant that shapes everything: **no tensor is ever inferred, simulated, or
reconstructed.** Every displayed value must be a tensor the running model actually
produced. The client refuses to save or display a capture that cannot prove this.

### History: there is no llama.cpp any more

Earlier versions shipped `instrumented-llama.cpp/`, a fork whose
`tensorscope-capture-runner` streamed tensors over HTTP/JSONL. **That fork is deleted and
must not come back.** Requiring users to build a CUDA C++ project made the app
undistributable as open source. PyTorch forward hooks give the same guarantee — real GPU
tensors, no reconstruction — with `pip install -r requirements.txt`. If you find leftover
references to `TENSORSCOPE_RUNNER_URL`, `CaptureClient`, `/v1/capture/generate`,
`k_tensor_names`, or `gpt-oss:20b`, they are stale.

## Commands

```bash
python -m venv .venv                                        # see requirements.txt: MUST be a venv
./.venv/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
./.venv/Scripts/python.exe -m pip install -r requirements.txt
npm --prefix explainer install                              # explainer only; Node 18+

./.venv/Scripts/python.exe TensorScope.py                   # launch the GUI
./.venv/Scripts/python.exe TensorScope.py --demo            # browse saved runs, never imports torch
./.venv/Scripts/python.exe TensorScope.py --db PATH         # open another runs database

npm --prefix explainer run build                            # build explainer/dist
./.venv/Scripts/python.exe explainer_server.py              # serve it on 127.0.0.1:8765
./.venv/Scripts/python.exe capture_fixture.py "prompt"      # capture into explainer_runs.sqlite3

./.venv/Scripts/python.exe TensorScope.py --self-test       # torch-free: persistence + display helpers
./.venv/Scripts/python.exe test_recap.py                    # every recap view over every saved run (~2 min)
./.venv/Scripts/python.exe test_explainer_server.py         # served slices bit-exact, DBs byte-identical after
npm --prefix explainer test                                 # vitest: math, layout, arc geometry, ruler
npm --prefix explainer run check                            # svelte-check (3 known type errors in QKVNode/RopeNode)
./.venv/Scripts/python.exe verify_capture.py                # real model, real capture, full assertions
./.venv/Scripts/python.exe verify_capture.py Qwen/Qwen3-4B  # verify the default model too
```

The README has a one-paste Windows PowerShell block that does all the setup and launches
the explainer; keep it working when you change install steps.

`verify_capture.py` defaults to `Qwen/Qwen2.5-0.5B-Instruct` because it exercises the
mechanism cheaply. Run it against `Qwen/Qwen3-4B` as well before trusting a change: Qwen3
adds QK-norm and a head_dim decoupled from `hidden_size / num_heads`, which has caught
shape assumptions that the 0.5B model does not.

### Environment landmines (both cost real debugging time)

- **Never install torch into an Anaconda base env.** Conda's MKL and pip's torch both
  ship `libiomp5md.dll`, giving `OMP: Error #15`. The documented workaround
  (`KMP_DUPLICATE_LIB_OK=TRUE`) warns it "may silently produce incorrect results", which
  disqualifies it for a tool whose entire purpose is exact numerics. Use a venv.
- **Blackwell / sm_120 (RTX 50-series) needs cu128 wheels.** Default PyPI torch has no
  kernels for it (and on Windows is CPU-only anyway).
  `pip install --index-url https://download.pytorch.org/whl/cu128 torch`.

## How capture works

`ModelCapture` (in `TensorScope.py`) installs two mechanisms:

1. **A registered attention backend.** `CaptureAttention` mirrors the model file's own
   `eager_attention_forward` line for line and keeps the pre-softmax `scores` tensor it
   hands to softmax. Scores are not recoverable from hooks — nothing exposes them — so
   mirroring the function is the only way, and the mirror is checked (below).
2. **Forward hooks** on `embed_tokens`, `input_layernorm`, `q_proj`/`k_proj`/`v_proj`,
   `o_proj`, and the decoder layer itself, for the tensors that *are* module outputs.
   A `register_forward_pre_hook` on each `self_attn` points `CaptureAttention.sink` at
   that layer's slot before the module runs.

`attn_implementation="eager"` is mandatory. Fused/flash/SDPA kernels never materialize the
full attention matrix, so it cannot be captured — the same reason the old llama.cpp runner
disabled Flash Attention. Do not "optimize" this.

### Registering the backend: the trap that silently corrupts every capture

Register with `.register(name, fn)`, **never** `registry[name] = fn`, and register in
*both* registries:

```python
ALL_ATTENTION_FUNCTIONS.register(name, self.attention)          # transformers.modeling_utils
ALL_MASK_ATTENTION_FUNCTIONS.register(name, masks["eager"])     # transformers.masking_utils
```

Why: `GeneralInterface.__setitem__` writes to a per-instance `_local_mapping`, while
`masking_utils._preprocess_mask_arguments` tests membership against the class-wide
`_global_mapping` and treats a miss as "custom backend that needs no mask" — returning
`None`. A `None` mask makes the eager path skip masking entirely, so **attention becomes
bidirectional**: the model reads the future, every tensor still looks plausible, and every
value is genuinely computed, so nothing looks wrong. This bug produced `<|im_end|>` as the
answer to "What is the capital of France?". `_register_implementation` now asserts the name
reached `_global_mapping` and raises if it did not.

### The three verification gates

Any one of these failing makes `RunCapture.validate()` reject the run, so a corrupt
capture can never be saved or displayed:

| Gate | Metadata key | What it catches |
| --- | --- | --- |
| `capture_source` | `capture_source == "pytorch-forward-hooks"` | tensors from anywhere but the real capture path |
| Attention mirrors upstream, **on every captured call** | `faithful_to_upstream_eager`, `attention_calls_verified` | a transformers upgrade changing the eager math |
| Prefill logits identical to stock eager, bit for bit | `logits_match_stock_eager`, `logits_max_abs_diff_vs_stock_eager == 0.0` | capture perturbing the computation at all |

The last gate is the one that actually matters, and it is why the bidirectional-mask bug
was caught rather than shipped. Faithfulness alone is not sufficient: a perfect mirror of
the eager math fed a wrongly-built mask is still wrong, and it reported
`faithful: True` while the answer was garbage. `_verify_undisturbed` re-runs the same
prefill under stock `"eager"` and requires `delta == 0.0` exactly — not a tolerance.

Verification must also *cover* the run. `faithful` originally checked only layer 0's first
call and gave a false pass; `CaptureAttention` now re-runs upstream's implementation on
every call while a sink is attached, i.e. every layer of both captured phases.

## Capture scope and tensor set

Fixed scope: **prompt prefill + the first generated token.** Remaining tokens are
generated with capture off, purely so the reader sees a complete answer.

`REQUIRED_LAYER_TENSORS`: `normalized_input, q, k, v, q_attended, k_attended, v_attended,
attention_scores, attention_weights, attention_output, layer_output` — plus an
`embedding`. Both phases must cover the same layers and every layer must carry all of
them; `RunCapture.validate()` enforces it.

Two labeling distinctions the UI must keep honest, both of which were wrong once:

- `q`/`k`/`v` are raw projection outputs, **before RoPE** (and before QK-norm). The
  tensors that actually enter QKᵀ are `q_attended`/`k_attended`/`v_attended`, captured
  inside the attention call, post-RoPE and post-`repeat_kv` (so GQA is already expanded).
- `attention_output` is `o_proj`'s output — `W_o · concat(heads)`, the attention block's
  output. It is **not** "attention × V". Calling it that was a real mislabel.

If you change the captured set, update `REQUIRED_LAYER_TENSORS`, `TENSOR_LABELS` **and
`TENSOR_EXPLANATIONS`** together. `--self-test` asserts every required tensor has a label,
and asserts `TENSOR_EXPLANATIONS` and `TENSOR_LABELS` have *exactly* the same keys in both
directions — so a new tensor cannot reach the screen unexplained, and copy for a deleted
tensor cannot linger.

Beyond the per-layer set, `RunCapture.logits` holds the prefill logits row for the final
prompt position — the vector that chose the first generated token. It is stored, not
derived, and `validate()` requires `logits.argmax() == token_ids[0]` when present so a real
score list can never be shown next to the wrong word. It is optional purely for
back-compatibility: runs saved under schema 2 have none, and the recap degrades to a notice
rather than refusing them.

`MAX_CAPTURE_TOKENS = 256` bounds the prompt, because attention tensors grow with the
square of prompt length.

## Model support

Default is `DEFAULT_MODEL_ID = "Qwen/Qwen3-4B"`, configurable in the GUI. Requirements for
any model you point it at:

- It must answer real prompts coherently — the point is showing how an LLM *works*, and a
  tiny model that emits nonsense teaches nothing.
- It must be **dense, not MoE.** `REQUIRED_LAYER_TENSORS` describes a dense
  attention-then-MLP block; MoE routes through a router and experts between
  `attention_output` and `layer_output`, which the tensor set does not model. This is why
  the old `gpt-oss:20b` target is gone.
- The model file must expose `repeat_kv` and `eager_attention_forward` at module level;
  `CaptureAttention.__init__` raises `CaptureProtocolError` if not.

Measured VRAM: Qwen2.5-0.5B ≈ 1.0 GiB, Qwen3-4B ≈ 7.6 GiB peak (bf16, 36 layers, all
attention matrices retained). An 8B model in bf16 (~16.4 GB) does not fit 15.9 GB.

## Client architecture notes

- `ModelCapture` does the loading and capture. `LoadWorker` and `GenerationWorker`
  (`QThread`) keep both off the Qt event loop and marshal progress/text/results/errors
  back via signals.
- `RunDatabase` (SQLite, `DB_PATH` = `tensorscope_runs.sqlite3` beside the script, or the
  OS app-data folder in a frozen PyInstaller build) stores runs + tensors.
  Generated-token tensors are stored under a `first_generated_token:` name prefix and the
  embedding at `layer_index = -1`; `load()` reverses this convention. `final_logits` also
  rides at `layer_index = -1`, so **its branch in `load()` must precede the by-layer
  `else`** — falling through invents a `layers[-1]` that `validate()` then rejects for
  missing every required tensor, breaking every saved run. Arrays are `np.save`
  + zlib blobs (`array_to_blob`/`blob_to_array`) — dtype is preserved exactly, never
  downcast. `verify_capture.py` asserts a bit-exact round-trip.
- `tensor_to_numpy` widens bf16 to float32 because numpy has no bfloat16 dtype. This is a
  *widening* cast: lossless, and not the forbidden downcast. Everything else passes
  through untouched.
- `numeric_sample` / `display_matrix` sample tensors **for display only** (5×5 text
  preview, ≤96×96 heatmap). They must never mutate or replace persisted data.

### The recap is layered modules, and the layering is the point

```
tensorscope_content.py   pure copy + data; imports nothing of ours
tensorscope_common.py    presentation primitives (no journey logic)
tensor_widgets.py        TensorInspector, AttentionExplorer
tensorscope_views.py     the three journeys
tensorscope_ui.py        ComputationRecap, the shell
TensorScope.py           capture, persistence, app; imports the shell
```

`tensorscope_common` exists to break an import cycle: `MiniHeatmap` needs
`display_matrix` from `TensorScope`, so it imports it *inside* `__init__` — a module-level
import would run while `TensorScope` is still half-initialised. Don't move that import out.

- `ComputationRecap` (`tensorscope_ui`) owns the window, the palette, the banner, the
  provenance evidence card and the navigation. It knows nothing about tensors. Each view
  exposes the same small contract — a `NAV` list of `(stage key, label)`, `go_to(key)`,
  `current_stage()`, and the `stage_changed` / `context_changed` signals — and the shell
  drives its navigator, sidebar, breadcrumb and footer from those alone, so adding a mode
  is a row in `MODES`, not a layout change. Views other than the default are built on
  first visit.
- Three modes, in the order a reader should meet them. **Understand** (`LearnView`, the
  default) asks five questions a person actually asks — prompt & response, tokens,
  building context, choosing each token, limits — and puts the explanation *above* the
  numbers. **Internals** (`InternalsView`) walks the same capture by architecture:
  embedding, one decoder layer's six steps, vocabulary scores, the next pass. **Raw
  tensors** (`RawView`) is phase/layer/tensor pickers over a full `TensorInspector`, so
  retiring the old exhaustive view lost nothing — every array stays reachable in two
  clicks, unframed.
- `InternalsView` follows one fixed disclosure ladder per layer step: purpose → diagram →
  equation → dimensions → tensor. The array is the *last* rung, never the first thing on
  screen. Level 2 (`STEP_FLOW`) is deliberately numberless; level 4 reads its dimensions
  off the captured arrays rather than the config, so a shape on screen is always this
  run's.
- Copy never lives inline in a widget. `TENSOR_LABELS`, `TENSOR_EXPLANATIONS`,
  `LEARN_STAGES`, `INTERNALS_STAGES`, `INTERNALS_STEPS`, `WHAT_WE_KNOW`,
  `WHAT_WE_CANNOT_CONCLUDE`, `STOP_REASONS` and the explainer's `EXPLAINER_OPERATIONS`
  are all in `tensorscope_content`.
- `tensorscope_content` also holds a guided-lesson script (`LESSON_SCENES`, `REVEALS`,
  `TERMS`, `CHECKPOINTS`) from an unfinished "quizlet mode". No view renders it yet:
  Understand is still `LearnView` over `LEARN_STAGES`. When a `LessonView` is written,
  swap it in `tensorscope_ui.MODES` and the `TensorScope.py` import together; importing a
  view that doesn't exist is what broke the app on main once.
  `--self-test` formats every stage's copy against `learn_facts()`, so a stage naming a
  field that function does not supply fails the test instead of raising `KeyError` in front
  of a reader.
- Every number on screen carries an evidence tier (`EVIDENCE_OBSERVED`,
  `EVIDENCE_UNATTESTED`, `EVIDENCE_DERIVED`, `EVIDENCE_CONCEPTUAL`). Four tiers, not
  three: candidate scores for generated tokens after the first are real forward-pass
  output that no verification gate re-derived, and they must not look identical to a tensor
  that survives all three gates. Anything TensorScope itself computed for the screen —
  a ranking, a margin, an argmax — is `EVIDENCE_DERIVED`, and anything the architecture has
  but this capture did not keep (A@V, the residual sum, the MLP interior, the learned weight
  matrices) is described and badged `EVIDENCE_CONCEPTUAL` rather than reconstructed.
- `Disclosure` builds its body only when toggled, which is what keeps a 36-layer model from
  constructing 70+ matplotlib canvases up front — and is why `test_recap.py` clicks every
  one of them open. `test_every_view_stage_builds_from_real_captures_without_mutating_them`
  walks all three views over every saved run (both phases, every layer, all six layer
  steps, every generated token) and re-hashes the capture afterwards; a lazily-built stage
  nobody visits would otherwise carry a stale attribute name indefinitely, which is exactly
  how the previous rework broke.

### On the softmax cross-check

`softmax(captured_scores)` matches `captured_weights` to ~2e-3, not exactly, and the
tolerance is `4e-3`. That is not slop: upstream computes softmax in float32 then casts
back to the model dtype, and bf16 has an 8-bit mantissa, so the relative step is
2⁻⁸ ≈ 0.0039. The measured disagreement (1.9e-3) sits right where that predicts. Don't
"fix" it by loosening further or by recomputing in float32 — the captured weights are the
ones the model used.

## The browser explainer

`explainer_server.py` is a stdlib `ThreadingHTTPServer` bound to `127.0.0.1` that serves
`explainer/dist` plus a small JSON/binary API. It imports `TensorScope` for the capture
core only and must stay **read-only**:

- `ReadOnlyDatabase` overrides `RunDatabase` so `_setup()` never writes and every
  connection is SQLite `mode=ro`. `test_explainer_server.py` hashes each database before
  and after and fails if a byte changed.
- Every run goes through `RunDatabase.load()`, so `RunCapture.validate()` gates what the
  browser can see; a refused run answers 422.
- `/api/runs/<key>/tensor?phase&layer&name&sel` returns raw little-endian float32 with
  `X-Shape` / `X-Source-Shape` headers. It refuses anything not already float32 rather than
  casting, and `parse_selector` accepts only ints and plain slices (no steps, no fancy
  indexing). Slices are bit-exact; the test checks that against `load()`.
- The static handler refuses any path that resolves outside `explainer/dist`
  (`test_static_files_stay_inside_dist`).
- Model structure (QK-norm, norm/MLP classes) comes from `architecture()`, which
  instantiates the model class on the **meta device** from the local HF cache with
  `local_files_only=True`; it never downloads or allocates weights, and reports
  "unavailable" instead of guessing. It runs under `_ARCH_LOCK`: without it, concurrent
  first requests raced the `transformers` import and `lru_cache` kept the failure, so
  every token lost its text until a restart.

The web app (`explainer/src`):

```
lib/api.ts          fetch + slice cache (captures are immutable, so slices never go stale)
lib/state.svelte.ts the single selection (run, phase, position, layer, head, op, level)
lib/layout.ts       ORDER, the 11 steps of a layer (the rest only serves the unused Diagram)
lib/math.ts         index helpers + exact float32 formatting (f32), tested
lib/color.ts        the data colour scales
lib/landing.ts      arc geometry and drawing shared by the intro and the stage (tested)
lib/ruler.ts        layer ruler physics: spacing, throw, rubber band (tested)
lib/icons.ts        Feather icon paths from Figma's Simple Design System
components/         Stage (token row + arcs), LayerMap (steps on a line), Dock (step, play,
                    layer ruler), Landing (intro), one component per step's detail view
components/ui/      SDS primitives ported to Svelte (Button, Select, Tabs, Switch, …)
```

- `Diagram.svelte` and `TokenStrip.svelte` are the old graph view. Nothing imports them;
  they are due for deletion, along with the fisheye code in `lib/layout.ts`.
- The look is graphite, dark by default with a light version, on the structure of Figma's
  Simple Design System. `app.css` holds the `--sds-*` tokens and the short aliases
  components use (`--card`, `--ink`, `--fg-*`, `--sel` …). The graphite values are in the
  two theme blocks at the end, and both must list the same tokens because the light block
  also matches `:root`. Change a token, not every component. Geist and Geist Mono ship in
  `public/fonts/`. Every animation must stop under `[data-motion=off]` and
  `prefers-reduced-motion`.
- Arcs come only from captured rows: `attention_weights`, or `attention_scores` on the
  Scores step. The caption states the scaling. Rows crossfade and are never interpolated,
  masked keys get no arc, and `Stage` draws a slice only if it matches the current
  selection.
- Play (`App.svelte`) walks `ORDER` step by step, moves to the next layer at `norm`, and
  stops after the last layer.
- Colour rule: amber (`--sel`) means **your selection only**: the chosen token, layer,
  pinned row/key and the current step. Data scales must never approach it. Values use
  blue/rose diverging, attention weights a cyan sequential ramp (`lib/color.ts`).
- Every displayed number is a captured value or labelled derived (`.derived`), matching
  the evidence tiers of the desktop recap. The A·V mix, residual sum and MLP interior are
  not captured and are shown as conceptual, never computed in the browser.
- `vite.config.ts` targets `chrome87` (Qt 5.15 WebEngine) so the same bundle could later
  be embedded in the desktop app.
- Design notes and the operation→tensor map: `docs/explainer-v1.md`.

## Packaging

`build/` holds PyInstaller scripts (`build_windows.ps1`, `build_macos.sh`,
`build_linux.sh`, `tensorscope.spec`) that bundle CPU-only torch from
`requirements_bundle.txt`; `INSTALL_GPU.md` covers swapping in a CUDA build.
`requirements_demo.txt` is the torch-free set for `--demo`.
