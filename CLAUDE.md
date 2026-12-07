# CLAUDE.md

Guidance for Claude Code in this repository. This file is deliberately short: it is
loaded into every session, so the detail lives in `docs/` and is read only when a task
needs it. **Read the doc for the area you are about to change before changing it.**

| Read | Before touching |
| --- | --- |
| [docs/capture.md](docs/capture.md) | `ModelCapture`, `CaptureAttention`, the three gates, `RunCapture`, the tensor set, the saved-run fixture, model support |
| [docs/architecture.md](docs/architecture.md) | threads and crash handling, `RunDatabase`, the recap's ten modules, navigation (`go_to`), the variable registry, styling, copy, evidence tiers |
| [docs/redesign.md](docs/redesign.md) | anything on branch `recap-zoom-levels`: goal, hard limits, status, decisions already made, the Phase 3 plan |
| [docs/redesign-phase2-history.md](docs/redesign-phase2-history.md) | only if you need Phase 2's plan or the `d1e59e9` merge history |

## Working within the context window

The source files are large: `tensorscope_content.py`, `TensorScope.py`,
`tensorscope_diagrams.py`, `test_recap.py`, `tensorscope_common.py` and
`tensorscope_operations.py` are each 25-35k tokens. Reading several of them whole fills the
window before any work is done.

- **Never read a large file whole.** Grep for the symbol, then Read with `offset`/`limit`
  around it.
- **Read only the doc for the area you are changing**, and only the section you need.
- **Keep command output short.** `test_recap.py` prints a line per test: pipe it through
  `tail -n 40`, or run single tests by name. Never paste a full log into the conversation.
- **Delegate wide searches** to a subagent and keep only its conclusion.
- **One phase per session.** Commit, update the status in `docs/redesign.md`, then
  `/clear` before starting the next phase.
- **Never open `tensorscope_runs.sqlite3` with a reader that prints content.** It is a
  183 MB hashed test fixture: open it `mode=ro` and query only counts or shapes.

## What this is

TensorScope inspects the *exact* intermediate tensors produced during a real local LLM
forward pass, so a reader can watch an actual model answer an actual prompt. It is a
single PyQt5 desktop app:

- **`TensorScope.py`** — loads a Hugging Face causal LM **in-process**, runs it with a
  custom eager attention implementation plus forward hooks, persists every captured
  tensor to SQLite, and renders a read-only two-page "Computation Recap": one scrollable
  worked calculation over the capture (tokenization, embeddings, per-layer Q/K/V before and
  after RoPE, attention scores/weights, attention block output, layer output, the token
  decision and the continuation), plus an illustrated reference in the same order and
  notation.
- **`verify_capture.py`** — loads a real model and proves the capture is faithful and
  complete. This is the test suite that matters; `--self-test` only covers the
  torch-free helpers.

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
./.venv/Scripts/python.exe -m pip install -r requirements.txt

./.venv/Scripts/python.exe TensorScope.py                   # launch the GUI
./.venv/Scripts/python.exe TensorScope.py --self-test        # torch-free: copy, parity, display helpers
./.venv/Scripts/python.exe test_recap.py                    # the recap, over the real saved runs
./.venv/Scripts/python.exe test_threading.py                # where torch is imported, and on which thread
./.venv/Scripts/python.exe tensorscope_diagrams.py          # the diagram gallery, both themes
./.venv/Scripts/python.exe verify_capture.py                # real model, real capture, full assertions
./.venv/Scripts/python.exe verify_capture.py Qwen/Qwen3-4B  # verify the default model too
./.venv/Scripts/python.exe verify_capture.py --reload       # load twice: unload() frees VRAM, gates still pass
```

`verify_capture.py` defaults to `Qwen/Qwen2.5-0.5B-Instruct` because it exercises the
mechanism cheaply. Run it against `Qwen/Qwen3-4B` as well before trusting a change: Qwen3
adds QK-norm and a head_dim decoupled from `hidden_size / num_heads`, which has caught
shape assumptions that the 0.5B model does not.

`test_recap.py` is the one to run after any UI change: 57 tests over every saved run, no
torch, no GPU, about three minutes. It takes an optional database path first, then
test names — `test_recap.py SavedCaptureTests.test_token_span_selection_matches_the_recorded_candidates`
runs one. (It only treats the first argument as a database when it looks like one, so
passing a bare test name works.)

`test_threading.py` is separate from it on purpose, and `test_recap.py` must never import
it. The recap suite's hard property is that the recap reads with no model library present
at all — it installs a meta path finder that fails the run the moment `torch` or
`transformers` is imported. The threading tests need the opposite: *stub* torch and
transformers modules in `sys.modules`, so they can watch which thread calls into them.
Twelve tests, a second, no GPU.

The diagram gallery is a visual check, not a test: it lays every QPainter widget out in both
token sets so they can be eyeballed without loading a model or opening a capture.

### Environment landmines (both cost real debugging time)

- **Never install torch into an Anaconda base env.** Conda's MKL and pip's torch both
  ship `libiomp5md.dll`, giving `OMP: Error #15`. The documented workaround
  (`KMP_DUPLICATE_LIB_OK=TRUE`) warns it "may silently produce incorrect results", which
  disqualifies it for a tool whose entire purpose is exact numerics. Use a venv.
- **Blackwell / sm_120 (RTX 50-series) needs cu128 wheels.** Default PyPI torch has no
  kernels for it. `pip install --index-url https://download.pytorch.org/whl/cu128 torch`.

## Rules that hold everywhere (details in the docs above)

- **No tensor is ever inferred, simulated or reconstructed.** Every displayed value is a
  tensor the model produced, or is labelled as derived for the display. Forbidden: RMS or
  norms of X / X_norm, differences of captured tensors, and H, F or Z beyond operation 8's
  single worked scalar of A @ V.
- **Never weaken verification.** The three gates (capture source, attention mirrors
  upstream eager on every call, prefill logits bit-identical to stock eager with
  `delta == 0.0`) reject any run that fails. `attn_implementation="eager"` is mandatory.
  Register attention backends with `.register()`, never `registry[name] = fn`.
- **Four evidence tiers** (`EVIDENCE_OBSERVED`, `EVIDENCE_UNATTESTED`, `EVIDENCE_DERIVED`,
  `EVIDENCE_CONCEPTUAL`) label every number. How a tier is drawn may change; what it may
  show may not. Logits are never shown as percentages.
- **Capture labelling:** raw `q`/`k`/`v` are before RoPE and QK-norm; `q_attended` etc. are
  what enter QKᵀ; `attention_output` is `o_proj`'s output, **not** A×V.
- **The recap reads saved runs without torch.** No recap module imports `TensorScope` at
  module scope, diagrams never import it, and the import DAG is enforced by
  `test_recap.ModuleLayeringTests`.
- **Torch runs on one worker thread**, pre-imported on the GUI thread by
  `preimport_model_stack()`. Slots catch `BaseException`. Empty layouts only with
  `clear_layout`.
- **Copy lives in `tensorscope_content.py`**, never inline in a widget.
- **The DB fixture is never written.** Its SHA-256 must be unchanged after any test or
  script.
- **Before committing:** `--self-test`, `test_recap.py` and `test_threading.py`, all with
  `QT_QPA_PLATFORM=offscreen`.
- **Screenshots for review use the real Windows Qt platform, not offscreen.** Offscreen
  renders no text on Windows and adds a horizontal scrollbar. The driver is
  `C:\Users\Expertician\TensorScope\screens\shoot.py`. Look at every PNG before
  reporting it.
- **Windows line endings:** writing a repo file from Python in text mode turns LF into
  CRLF. Use the Edit tool or write bytes.
- Commit only when asked. Never push or open a PR unless asked.

## Redesign status (keep this current; full handoff in docs/redesign.md)

Branch `recap-zoom-levels`. Presentation only. Stop after every phase for the user's
review of screenshots.

- Phase 1 (copy and hierarchy): done and reviewed.
- Phase 2 (Level 0 outcome and Level 1 map, in the `input` preface): done; defects fixed in
  `1a8b2c9`. **Awaiting the user's review of real Windows screenshots** in
  `screens/phase2/`.
- Phase 3 (operation cards): **superseded** on 2026-12-06 by the walkthrough rebuild. Do not
  continue it.
- **Walkthrough rebuild: W0 done, W1 next.** Read `concepts_brief.md`, then the
  "Walkthrough rebuild" table at the top of `docs/redesign.md`. Go **step by step**: one
  stage per session, stopping at the smallest checkpoint that shows visible progress
  (usage is limited). Then screenshots and the user's review.
- Phase 4 (packaging the .exe and a download page): out of scope; do not touch `build/`.
- Known red test, by agreement: `test_a_section_stays_a_readable_height_at_laptop_width`
  (3 failures). Phase 3 must bring it back under its existing bounds; never loosen them.
- Decided: `FOLLOW_DECIDING_POSITION = False`. Do not flip it without the user.
