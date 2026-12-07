# TensorScope: Step-by-Step Walkthrough

* **Author:** LakshyaVason
* **Date:** 2026-12-06
* **Status:** brainstorm done and reviewed by 7 lenses. **Decided: full rebuild of the
  recap's presentation in PyQt5.** Stage plan: `docs/redesign.md` → "Walkthrough rebuild".

## Overview

Earlier UI passes were briefed only as "make it less AI-generated", so they changed colours
and spacing and left the structure alone. The two real problems:

- **Saved Runs** was a bare list of near-identical rows (`#7 date | favorite color?`), with
  nothing to choose between.
- **What it opens** is a single recap page about 27,000 px tall that shows everything at once.

The audience is first-time engineers and students. They want to watch a prompt become
tokens, then vectors, then matrix products, then the chosen token. The model to copy is
Wolfram Alpha / Mathway: one step at a time, each with its input, its rule and its result,
and "show more" only when asked.

The capture (hooks, three gates, evidence tiers, real tensors only) is approved and **does
not change**.

## Analysis

1. **The toolkit is not the problem.** The problem is sequence and story. Moving to a web UI
   would mean a second renderer that has to re-prove the no-reconstruction rule and the
   evidence tiers, plus a Chromium runtime in the .exe. Stay in PyQt5, and keep the option
   open through a Qt-free step-data module.
2. **"Weighted mix" has no captured tensor.** A×V is computed and thrown away.
   `attention_output` is o_proj's output. That step shows the captured attention-weight row,
   the V rows and the one allowed worked number (`mix_example`, tensorscope_operations.py),
   and it says plainly that the full mix is not stored.
3. **Don't skip the hidden work.** Between the mix and the layer output sit o_proj, the
   residual add and the feed-forward network. One labelled step ("the layer refines it; not
   captured") stops the reader thinking the mix *is* the layer output.
4. **"Summarise the other layers" is where forbidden maths creeps in** (norms of X,
   differences between layers, a logit lens). Summaries may only *select* captured values.
   Reuse `layer_summary_rows`.
5. **Saved Runs needs no schema change.** `list_runs` already returns `response`. The model
   name is in `metadata_json`, so read it with `json_extract` rather than calling `load()`,
   which reads every tensor. Every saved run has passed all three gates, so a gates column
   would always say pass.
6. **Measure "presentable".** Pass bar: someone who knows matrices but not transformers
   opens run 7 and, without help, explains which token was chosen and which step decided it.
7. **Settle the work already in flight first.** The uncommitted restyle, Phase 2 (not yet
   reviewed) and the Phase 3 scaffolding (`3ff6a84`) all assume the long scroll. Retire
   Phase 3 so that two presentations never live side by side.
8. **Tests.** The tests for page behaviour (`go_to`, the 13 anchors, scroll tracking, the
   height test that is red by agreement) die with the scroll, but only with the user's OK.
   The tests for the rules (one tier per operation, where unattested values go, "not
   probabilities", mix totals, legacy runs) are ported to assert on step data.

## The steps

| # | Step | Shows (real captured data) | Tier |
|---|------|----------------------------|------|
| 1 | Your prompt and the answer | prompt, response, chosen token | observed |
| 2 | Text → tokens | token ids and spellings (`readable_spelling`) | observed |
| 3 | Tokens → vectors | embedding row slice | observed |
| 4 | Each token asks, advertises, offers | `q_attended` / `k_attended` / `v`, one head | observed |
| 5 | Who looks at whom | attention scores → weights row | observed |
| 6 | Mixing in context | A row + V rows + one worked number | observed + 1 derived |
| 7 | The layer refines it | o_proj output; "FFN + residual, not captured" | observed / conceptual |
| 8 | Repeat for every layer | selected captured values per layer only | observed |
| 9 | A score for every word | `final_logits` top-k, never as % (`LOGITS_UNAVAILABLE` fallback) | observed |

Each step has a one-line explanation of each new term (token, embedding, head, RoPE,
QK-norm, softmax, logits), the operation in plain notation, the real slice, and the controls
**Next** and **Show full tensor** (the existing `RawTensorDialog`).

## Goals vs. Non-Goals

* **In scope:** Saved Runs as a run picker; a 9-step walkthrough of one run with one layer
  in depth; the first-timer test passes; every rule test passes.
* **Out of scope:** changing the capture or the schema; a web UI; packaging (Phase 4); new
  per-layer statistics.

## Alternatives Weighed

* **Re-skin again.** Rejected by the author: it was tried several times and changed nothing
  structural.
* **Fix only Saved Runs.** Rejected as the whole answer: the list is only the doorway. It is
  kept as the first, cheap stage.
* **Fold the sections of the existing scroll page.** Rejected: it stays one long page.
* **Re-sequence the existing operation builders into steps.** Rejected by the author: those
  views carry the look being left behind. Their *data* functions are reused; the *widgets*
  are new.
* **Web UI.** Rejected for now (Analysis 1). Revisit only if a PyQt5 step fails the
  first-timer test because of something Qt can't draw.

## Key Decisions & Staging for Next Steps

See `docs/redesign.md` → "Walkthrough rebuild". One stage per session, and each stage ends
in a commit, real Windows screenshots and the user's review. Keep checkpoints small.
