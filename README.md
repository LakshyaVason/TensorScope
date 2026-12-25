# TensorScope

Watch a real language model answer a real prompt, and inspect the *exact* tensors it
produced while doing it.

TensorScope loads a Hugging Face causal LM into its own process, runs it with a custom
eager attention implementation plus PyTorch forward hooks, and keeps every intermediate
tensor from the run: tokenization, embeddings, per-layer Q/K/V before and after RoPE, the
pre-softmax attention scores, the attention weights, the attention block output, each
layer's output, and the logits that chose the first answer token.

**No value is ever inferred, simulated, or reconstructed.** Everything displayed is a
tensor the running model actually computed. Before a run can be saved or displayed,
TensorScope re-runs the same prefill with stock attention and requires the logits to match
bit for bit. If the capture machinery perturbed the computation at all, the run is thrown
away rather than shown to you.

There are two ways to look at a run:

- **The desktop app** (`TensorScope.py`, PyQt5) loads a model, captures a run, saves it,
  and opens a Computation Recap with three modes: *Understand*, *Internals* and
  *Raw tensors*.
- **The browser explainer** (`explainer/` + `explainer_server.py`) follows one token
  through a decoder layer, with arcs showing where it attends. It reads saved runs only, so it
  needs no model, no GPU and no internet.

---

## Quick start on Windows

Open **PowerShell** in the folder you cloned and paste this whole block. It creates the
virtual environment, installs everything, builds the explainer, and opens it in your
browser. It is safe to paste again: steps that are already done are skipped.

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -c "import torch, transformers, PyQt5" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $py -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
    & $py -m pip install -r requirements.txt
}
if (-not (Test-Path explainer\node_modules)) { npm --prefix explainer install }
npm --prefix explainer run build --silent -- --logLevel error
& $py explainer_server.py
```

The explainer opens at http://127.0.0.1:8765/. Press `Ctrl+C` in the terminal to stop it.

- **No saved runs yet?** Capture one first, from the desktop app (replace the last line
  with `& $py TensorScope.py`) or from the terminal:
  `& $py capture_fixture.py "The cat sat beside the other cat."`
- **Desktop app instead of the explainer:** replace the last line with
  `& $py TensorScope.py`.
- **No NVIDIA GPU:** the cu128 line installs a CUDA build of torch, which still runs on
  CPU, only slowly. For a smaller download, use `& $py -m pip install torch` instead.
- The block needs **Python 3.10+** and **Node.js 18+** on your `PATH`. Don't run it from
  an Anaconda prompt (see [Install](#install)).

## Requirements

- **Python 3.10+**
- **Node.js 18+**, only to build the browser explainer.
- **An NVIDIA GPU is strongly recommended** for capturing. CPU works but is slow. The
  default model needs about **8 GB of VRAM**; see [Choosing a model](#choosing-a-model)
  for smaller options. Viewing saved runs needs no GPU.
- ~8 GB of disk for the default model weights (downloaded once, cached by Hugging Face).

## Install

> **Use a virtual environment.** Do not install into an Anaconda base environment: conda's
> MKL and pip's torch both ship `libiomp5md.dll`, which produces `OMP: Error #15`. The
> usual workaround for that error warns it "may silently produce incorrect results", which
> is unacceptable for a tool whose entire purpose is exact numbers.

```bash
git clone <this-repo>
cd TensorScope
python -m venv .venv
```

**Windows**

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
./.venv/bin/python -m pip install -r requirements.txt
```

On Windows, PyPI's default torch is CPU-only, which is why torch comes from the CUDA 12.8
index first. That index is also the one RTX 50-series (Blackwell, sm_120) cards need.
Check that your card is covered:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

**Browser explainer** (any OS):

```bash
npm --prefix explainer install
npm --prefix explainer run build
```

## The desktop app

```powershell
.\.venv\Scripts\python.exe TensorScope.py        # Windows
./.venv/bin/python TensorScope.py                # Linux/macOS
```

The sidebar has **Live Capture**, **Saved Runs**, **Settings** and **About**.

1. **Settings → Model:** leave the default (`Qwen/Qwen3-4B`) or type another Hugging Face
   model id, then click **Load**. The first load downloads the weights, so expect a wait;
   the status line reports progress.
2. **Live Capture:** type a question into **Prompt** (for example *What is the capital of
   France?*) and click **Run Capture**. The answer streams into **Response**, the run is
   saved, and the Computation Recap opens.
3. **The recap** has three modes, meant to be read in order:
   - **Understand**: what the model did with this prompt: the tokens it received, how
     context is built, why each token was chosen, and what the capture can't tell you.
   - **Internals**: the architecture one step at a time: embedding, the six steps of a
     decoder layer, vocabulary scores, and the next pass.
   - **Raw tensors**: every captured array, picked by phase, layer and tensor.
4. **Saved Runs** lists every past capture. Select one and click **Open Recap** to reopen
   it. The stored tensors are the original values at their original dtype. **Choose
   Database…** opens a database from somewhere else.

Command-line options:

| Option | What it does |
| --- | --- |
| `--db PATH` | open this runs database instead of the default |
| `--demo` | browse saved runs only; never imports torch (also the automatic fallback when torch is missing) |
| `--self-test` | fast torch-free check of persistence and display helpers |

To browse saved runs on a machine with no GPU, `requirements_demo.txt` installs only
numpy, matplotlib and PyQt5; then run `TensorScope.py --demo`.

Prompts are capped at **256 tokens**, because attention tensors grow with the square of the
prompt length.

## The browser explainer

```powershell
.\.venv\Scripts\python.exe explainer_server.py                 # opens http://127.0.0.1:8765/
.\.venv\Scripts\python.exe explainer_server.py --no-browser --port 8766
.\.venv\Scripts\python.exe explainer_server.py --db path\to\runs.sqlite3   # repeatable
```

By default it serves every run in `tensorscope_runs.sqlite3` and `explainer_runs.sqlite3`.

The first visit opens on an intro screen. Its moving background is the run's own tokens,
with arcs drawn from the captured attention weights as they change across the layers.
Hover a token to see where it attends, click one to start there, or press `Enter` or
**Open the figure**. It shows once per browser session; **Skip intro** turns it off for
good, and `?intro=1` (or `?intro=0`) in the URL forces it on (or off). The app opens in the
dark theme; switch it in the header or with `?theme=light`.

Pick a run from the header. The prompt's tokens sit on one row, followed by the first
generated token, and arcs show how strongly the chosen token attends to each earlier one:

- **Click a token** to follow it. **Hover** one to read its exact value in the bar at the
  bottom. **Click an arc** to pin it.
- **The line at the top** is one decoder layer, step by step, with the residual stream
  running past attention and the MLP. Click a step to open it, or hover it for its tensor
  shape. Dashed steps were not captured, so they show no numbers.
- **Scores, Softmax and Heads** draw arcs; switch to *Arcs + numbers* or *Inspect* (the full
  matrix or map) at the top right.
- **A·V** stands each token's captured value on the row as a small coloured column, fainter
  where its weight is small. Hover a cell for its number. The other steps show the chosen
  token's vector rising out of it.
- **The dock at the bottom** has step back, play and step forward, plus a layer ruler you can
  drag, throw or tap. Its **Head** button opens the head, speed and motion settings.
- **Play** walks through the steps, then on to the next layer. Turning **Motion** off stops
  the animation (so does the system's reduced-motion setting).
- **Keys:** `←` `→` step, `↑` `↓` layer, `[` `]` head, `I` inspect, `Esc` back or unpin,
  `Space` play/pause. With a token focused, `←` `→` move along the tokens instead; with the
  ruler focused, all four arrows change the layer.

The server is read-only and bound to `127.0.0.1`. It opens databases with SQLite
`mode=ro`, and every run still passes the full validation before the browser sees it.

To capture a prompt into a separate database just for the explainer (loads the model, so a
GPU is recommended):

```powershell
.\.venv\Scripts\python.exe capture_fixture.py "The cat sat beside the other cat."
.\.venv\Scripts\python.exe capture_fixture.py "Your prompt" --model Qwen/Qwen2.5-0.5B-Instruct
```

Design notes, the operation-to-tensor map and the known limitations are in
`docs/explainer-v1.md`.

## Choosing a model

Any model you point TensorScope at must:

- **Answer real prompts coherently.** The point is to show how an LLM works; a tiny model
  emitting nonsense teaches nothing.
- **Be dense, not MoE.** The captured tensor set describes a dense attention-then-MLP
  block. Mixture-of-experts models route through a router and experts, which the recap does
  not model.
- Fit in your VRAM.

| Model | Layers | Peak VRAM (bf16, measured) |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B-Instruct` | 24 | ~1.0 GiB |
| `Qwen/Qwen3-4B` *(default)* | 36 | ~7.6 GiB |

If you have less than 8 GB of VRAM, start with `Qwen/Qwen2.5-0.5B-Instruct`. It answers
simple factual prompts well enough to follow the computation, though a 4B model is a much
better demonstration.

## Verifying the capture yourself

Don't take the "no simulated tensors" claim on trust. Check it:

```powershell
.\.venv\Scripts\python.exe verify_capture.py                # Qwen2.5-0.5B-Instruct: quick
.\.venv\Scripts\python.exe verify_capture.py Qwen/Qwen3-4B  # the default model
```

This loads a real model, runs a real capture, and asserts that:

- the capture attention implementation is **bitwise identical** to the transformers eager
  path, on **every** captured call (every layer, both captured passes);
- the prefill logits are identical to stock eager attention: max abs difference exactly
  `0.0`, not a tolerance;
- `softmax(captured scores)` reproduces the captured weights within bf16 rounding;
- every required tensor is present for every layer of both passes;
- the SQLite round-trip is bit-exact and never changes a dtype.

The other test suites need no GPU and only read your saved runs:

```powershell
.\.venv\Scripts\python.exe TensorScope.py --self-test     # persistence + display helpers, seconds
.\.venv\Scripts\python.exe test_recap.py                   # builds every recap view over every saved run, ~2 min
.\.venv\Scripts\python.exe test_explainer_server.py        # served slices are bit-exact; databases unchanged
npm --prefix explainer test                                # explainer index, number, arc and ruler helpers
```

## What gets captured

Capture scope is fixed: the **prompt prefill** plus the **first generated token.** Any
remaining tokens are generated with capture switched off, purely so you see a complete
answer.

Per layer, per pass:

| Tensor | What it is |
| --- | --- |
| `normalized_input` | layer input after RMSNorm |
| `q`, `k`, `v` | raw projection outputs, **before** RoPE and QK-norm |
| `q_attended`, `k_attended`, `v_attended` | the tensors that actually enter QKᵀ: after RoPE, with GQA heads already expanded |
| `attention_scores` | the pre-softmax matrix, exactly as handed to softmax |
| `attention_weights` | post-softmax attention |
| `attention_output` | `W_o · concat(heads)`, the attention block's output |
| `layer_output` | the decoder layer's output |

Plus the token embeddings for each pass, and the prefill logits row that chose the first
generated token.

## Where things are stored

- `tensorscope_runs.sqlite3`: runs captured by the desktop app, in the project directory
  (in a packaged build, in the OS app-data folder instead). Arrays are stored as compressed
  `np.save` blobs with the dtype preserved exactly. This file grows quickly; deleting it
  just clears your run history.
- `explainer_runs.sqlite3`: runs captured by `capture_fixture.py`.
- Model weights live in the standard Hugging Face cache, not here.

Both databases are git-ignored.

## Packaged builds

`build/` holds PyInstaller scripts (`build_windows.ps1`, `build_macos.sh`,
`build_linux.sh`, `tensorscope.spec`). They bundle CPU-only torch from
`requirements_bundle.txt`; `INSTALL_GPU.md` explains how to swap in a CUDA build afterwards.

## Troubleshooting

**`OMP: Error #15` / duplicate `libiomp5md.dll`**: torch was installed alongside conda's
MKL. Create a fresh venv and install there. Don't set `KMP_DUPLICATE_LIB_OK`.

**`no kernel image is available for execution on the device`**: your GPU needs newer CUDA
wheels than PyPI's default build. Install torch from the cu128 index as shown above.

**CUDA out of memory**: use a smaller model (`Qwen/Qwen2.5-0.5B-Instruct`) or a shorter
prompt. Attention tensors are retained for every layer, so memory scales with layer count
and with the square of the prompt length.

**The run was discarded with a message about logits differing**: that is the safety gate
working. It means the capture would not have shown you the tensors this model normally
computes, so nothing was saved. Most likely cause is a transformers version whose eager
attention path changed.

**The explainer page says `Run: npm --prefix explainer run build`**: the web app hasn't
been built yet. Run that command, or paste the quick-start block again.

**The explainer says "No saved runs found"**: capture a run with the desktop app or
`capture_fixture.py` first.

**`OSError: [WinError 10048]` when starting the explainer**: port 8765 is already in use,
usually by an explainer you started earlier. Close it, or pass `--port 8766`.
