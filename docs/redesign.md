# Redesign in progress: the recap's four zoom levels

> The full handoff for the phased redesign on branch recap-zoom-levels.
> Moved verbatim out of CLAUDE.md so it is read on demand rather than loaded into
> every session. CLAUDE.md is the index; where this file and CLAUDE.md disagree, ask.

## Walkthrough rebuild (replaces Phase 3; decided 2026-12-06)

The brainstorm in `concepts_brief.md` decided to rebuild the recap's presentation in PyQt5 as
a Wolfram-style walkthrough with 9 steps. **Phase 3 below is superseded. Do not continue it.**
The capture, the gates, the evidence tiers and the "no reconstruction" rule are unchanged,
and so are the hard limits below.

**How to work: go step by step.** One stage per session. Stop at the smallest checkpoint
that shows visible progress, because the user's usage is limited. Each stage ends with
`--self-test`, `test_threading.py`, real Windows screenshots (looked at before reporting) and
the user's review. Commit only when asked.

| Stage | What | Status |
|-------|------|--------|
| W0 | Saved Runs rows show `prompt → answer` and `#id · date` (label only, `_reload_runs`). | **done**, screenshots in `screens/walkthrough0/`. Not committed. `test_recap.py` not re-run |
| W1 | Commit the uncommitted restyle and W0 separately. Run the full `test_recap.py` (3 known height failures expected, no others). | next |
| W2 | Saved Runs picker: add the model name with `json_extract(metadata_json,'$.model')` in `list_runs`. **Ask the user first**, because it touches `RunDatabase`. | todo |
| W3 | `tensorscope_steps.py`, no Qt or torch: `build_steps(capture, facts) -> list[Step]`, where a Step holds its title, a gloss, the notation, slices with tiers and the full-tensor key. It reuses `mix_example`, `layer_summary_rows` and `VariableRegistry` resolution, and computes nothing new. Add it to `ModuleLayeringTests.ALLOWED`. | todo |
| W4 | One new step view, step 5 "Who looks at whom", on run 7. **Stop for review** and run the first-timer test (see the brief). | todo |
| W5 | The other 8 step views, plus a `WalkthroughPage` with a progress strip, Next/Back and Show full tensor (`RawTensorDialog`). Wire it to the Saved Runs button. | todo |
| W6 | Retire the scroll recap and the Phase 3 scaffolding (`3ff6a84`). Port the rule tests to step data. **Ask** before deleting the page-behaviour tests and the red height test. | todo |

### Goal and hard limits

Make the Computation Recap followable by an engineering student who knows vectors and
matrix multiplication but not transformers. It stays a PyQt5 desktop app that ships as a
PyInstaller `.exe`. It is **presentation only**. Do not change:

- **Capture, persistence and verification:** `ModelCapture`, `CaptureAttention`, the three
  gates, `RunCapture.validate()`, `RunDatabase`, `verify_capture.py`.
- **The no-reconstruction rule and the four evidence tiers.** How a tier is *drawn* may
  change; what each tier may *show* may not. The "Forbidden" list (RMS or norms of X,
  differences of captured tensors, H/F/Z beyond op 8's one scalar) applies to every new
  widget.
- **`tensorscope_runs.sqlite3`.** It is a hashed fixture: never write to it, and open it
  `mode=ro` in any script.
- **The module DAG** (`ModuleLayeringTests`). Diagrams take ints, strings and numpy
  slices, and never import `TensorScope`.
- **Copy lives in `tensorscope_content.py`**, never inline in a widget.

Target structure:
- **Level 0 · Outcome:** the prompt, the deciding position, the top-10 logits as scores,
  the margin.
- **Level 1 · Map:** a pipeline strip and a per-layer depth view.
- **Level 2 · Operation card:** Idea / Math / Your run, plus a "Go deeper" disclosure.
- **Level 3 · Raw tensors:** the existing `VariablePanel` and `RawTensorDialog`,
  unchanged.

### How the work runs

- Branch **`recap-zoom-levels`**, cut from `8be0d5a` on `UI-presentation`. One commit per
  phase, plus any follow-ups the user asks for. **Do not push or open a PR unless asked.**
  Never commit `output/` (untracked, unrelated).
- **Stop after every phase.** Show screenshots and wait for the user's OK before starting
  the next.
- **Gate for every phase:** `TensorScope.py --self-test`, `test_recap.py` and
  `test_threading.py` (commands in CLAUDE.md), run with
  `QT_QPA_PLATFORM=offscreen`.
- **Screenshots:** a throwaway driver, outside the repo, at
  `C:\Users\Expertician\TensorScope\screens\shoot.py`. Usage:
  `.venv/Scripts/python.exe -I shoot.py <out_dir> [prefix…]`. It mirrors `__main__`
  (`_make_qss(tokens)` plus Segoe UI 10), uses the real Windows platform with windows
  placed off-screen (`grab()` on an unmapped offscreen child crashes), and scrolls to a
  widget by `objectName` (`target=`) rather than by pixel offset. Shots so far are in
  `screens/phase1/` and `screens/phase1b/`.
- **Two traps that bit this redesign, both cheap to avoid:**
  - **Line endings.** Writing a repo file from Python in text mode on Windows turns LF into
    CRLF. Use the Edit tool, or write bytes. `TensorScope.py` and `test_threading.py` were
    already CRLF in the checkout; leave them that way.
  - **Losing a label's style.** `label()` / `measure_label()` style text through
    `objectName` (`journeyText`, `journeyMuted`, …). Renaming a label for a test hook
    drops that style and the text renders black. Give every renamed label its own QSS
    rule in `tensorscope_ui` (as for `#templateTokensWhy`, `#sinkNote`, `#sinkRule`).

### Status

| Phase | State | Commit |
| --- | --- | --- |
| 1 · copy and hierarchy | done, user reviewed, follow-ups applied | `3aed50b`, `a398a34` |
| 2 · Level 0 and Level 1 | **done**, all its tests green; not yet user-reviewed (no screenshots shown) | `637fc16` |
| 3 · operation cards | **in progress**, scaffolding only | `3ff6a84` |
| 4 · packaging and download page | out of scope; do not touch `build/` | — |

> **Not this redesign:** a separate `/unslop` styling pass lives alongside it on the same
> branch — one graphite/amber chrome palette in `tensorscope_common.py` plus the restyled
> main-window screens in `TensorScope.py` (committed `ece9b0b`, with later screen edits
> uncommitted). It touches only chrome, not the recap's structure, and stops after each
> phase for screenshot review in `screens/unslop/`. This file tracks the zoom-levels
> redesign only.

**Gate as measured on the current tree** (`QT_QPA_PLATFORM=offscreen`): `--self-test`
passes, `test_threading.py` is 12/12, and `test_recap.py` is 69 tests with **3 failures** —
all three the single known height item below. Everything else is green, including all of
Phase 2's own tests (the eight DiagramTests across the three widgets, the preface tier
test, the depth-highlight and pipeline-click tests). Re-measure rather than trusting this
line: it has been stale before.

**Known failing test, by agreement:** `test_a_section_stays_a_readable_height_at_laptop_width`
— all 3 remaining failures. It already failed on `8be0d5a` (scores 2779, mix 2655, total
25561, against limits of 2600 and 24000). After Phase 1 it was scores 2623, mix 2692, total
25704. It is now **scores 2623, mix 2692, total 27007**, with `continuation` (3222) the
largest section. Phase 2's preface did *not* push its own section over — `input` measures
2437, inside the 2600 bound. Phase 3 must bring the total back under the *existing* bounds.
Do not loosen them without asking.

**Decisions the user has already made** (do not re-ask):
- **`FOLLOW_DECIDING_POSITION = False`.** `3ff6a84` had set it `True`, so the notebook
  opened on the deciding position rather than the last typed word, and two Phase 1 contract
  tests (`test_the_decision_shifts_to_the_final_prompt_position` and
  `test_initial_focus_is_a_meaningful_prompt_token`) failed on all 7 runs. Reverted to
  `False` because `True` makes op 12's hand-off vacuous: `shift()` only draws the "you
  followed position N, but only position {final} chose" callout and its `follow_final` jump
  when the two positions differ, so with `True` neither is ever shown when the reader
  arrives, and the teaching moment Phase 1 built disappears. The affordance meant to
  replace it — a FocusChip entry offering "Follow ' color' (last typed word)" — is planned
  for Phase 3 but unimplemented, so `True` also left no one-click way back to the typed
  word. The measured cost of reverting is 171px on `decide` (2197 → 2368), which is the
  callout and the jump button reappearing; `input` dropped 2481 → 2437. Revisit only when
  the chip entry lands, and treat it as a three-part change — flag, both focus tests, chip
  entry — never the flag alone. The reasoning is repeated at the flag itself.
- An attention-weight percentage (`approx_share`) may appear anywhere, provided its section
  also shows `WEIGHTS_NOT_PROBABILITIES` or op 7's note. A test enforces this.
- Level 1 lives in the `input` section's preface, below Level 0. It is not a new anchor:
  `NAV`, `CHAPTERS` and the 13-anchor assertions stay unchanged.
- "Only DERIVED and UNATTESTED keep inline wording" covers CONCEPTUAL too, which gets a
  dashed edge (done in Phase 1).

**Open question for the user:** whether to merge each operation's `note` and `takeaway`
into one line. Three before/afters were proposed for ops 4, 7 and 12; nothing is applied.
Op 7's note is pinned word for word by the self-test, so merging it changes that assertion.
If approved, the merged line becomes the Phase 3 card footer.

**Facts checked against the DB** (run 7, Qwen3-4B, "favorite color?"; the same pattern
holds in all 7 runs):
- 12 of the 15 positions are template tokens. Position 14 (the final `"\n\n"`) chose `'I'`.
- For position 14, position 0 is the heaviest key in 29 of 36 layers (every layer from 7
  on), at 0.444–0.931 head-averaged.
- Layer 23 puts the most head-averaged weight on the typed tokens: 0.270. Its head 15 puts
  0.904 there, 0.672 of it on `"?"`.
- The top-two logit margin is 5.0.
- For position 4, feature 0 is X_next's largest coordinate in 21 of 36 layers.

### Phase 3 — operation cards

Files: content (`Operation.idea`, a `finding_*` caption per op with its
`NOTEBOOK_TEXT_FIELDS`, `FOLLOW_DECIDING_POSITION`); common (`OperationCard`, `PaneRow`,
magnitude bars on `AnnotatedValueRow`); operations (all 12 builders); diagrams (a
`set_typed(positions)` on the base class, with typed labels emphasised in MatrixGrid,
CausalMaskTriangle, SoftmaxBars, AttentionGrid, VocabularyProjection and LayerDepthView);
notebook (the FocusChip menu offers "Follow ' color' (last typed word)"); test_recap; and
this file.

1. **`OperationCard`**, three fixed panes:
   - **Idea:** one symbol-free sentence plus the existing structural sketch. Invented
     numbers go only inside an `Illustration`.
   - **Math:** `EquationRow`, `formula_block`, and one `shape_line` per operand.
   - **Your run:** two or three real values with magnitude bars, scaled to the largest
     *shown* value. That is display only, never a norm, and the caption states the scale.
     Plus one highlighted `finding` line.

   Under the panes, the footer (the merged note/takeaway line, if approved), then **one**
   "Go deeper" `Disclosure` holding the io_row, variable list, check, explorer, full grids
   and remaining notes. Nested disclosures stay.
2. **`PaneRow` layout:** Idea | Math in two columns, Your run full-width below, all stacked
   below `CARD_STACK_WIDTH = 720` (common). Drive it from the viewport resize that
   `_fit_column` already handles. `test_the_shell_fits_a_laptop_screen` must pass
   unchanged.
3. **Keep:** `AnchoredScrollPage`, go_to-scrolls-not-swaps, `ctx.slot` rebuilds, the
   registry, chips, the picker homes (head 6–8, layer 11, phase in the continuation), and
   op 8's `StepReveal` (it moves into Your run). Op 7's not-probabilities note must stay
   visible, not hidden in Go deeper, because the sink note relies on it.
4. **Default followed position:** `FOLLOW_DECIDING_POSITION = True` in content, the one
   switch to revert. `learn_facts()['focus_position']` uses it. `default_focus_position`
   becomes `typed_focus_position` and feeds the FocusChip shortcut. Op 12 then shows
   `focus_is_final` by default. Its "follow the final position" button is still offered
   whenever the reader has picked another position.
5. **This phase must also bring the height test back under its existing bounds.**
6. **Tests whose meaning changes.** Rewrite them rather than delete them, and tell the user
   about each:
   - `test_initial_focus_is_a_meaningful_prompt_token`: the default becomes the final
     position, and the chip offers the typed word.
   - `test_the_decision_shifts_to_the_final_prompt_position`: select the typed word
     first, then assert the same hand-off.
   - The section-height bounds.
   - `test_rounded_values_carry_their_exact_value`: the boxes now sit inside cards.
   - `test_controls_appear_where_they_explain_something`, if a picker moves into Go
     deeper.
   - New tests: cards stack below `CARD_STACK_WIDTH`; every op has three panes and exactly
     one Go deeper; typed positions are emphasised in every positional diagram.

### Phase 4 — out of scope

Packaging and the download page. Do not touch `build/`.

### Inline copy that predates this redesign

Some strings still live inline in `tensorscope_operations.py` (for example the "This phase
did not capture …" fallbacks and several diagram captions) and in `tensorscope_diagrams.py`
(drawn labels). New copy must go in content. Move these as you touch them, but do not sweep
them in a phase that is not about them.
