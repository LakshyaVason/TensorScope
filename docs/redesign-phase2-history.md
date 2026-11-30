# Redesign Phase 2: plan, completion notes and merge history

> Phase 2 is implemented; this is its plan and history, kept for reference.
> Moved verbatim out of CLAUDE.md so it is read on demand rather than loaded into
> every session. CLAUDE.md is the index; where this file and CLAUDE.md disagree, ask.

### Phase 2 — Level 0 and Level 1 (in the `input` preface)

Files: content, diagrams, operations (data builders), notebook (`_destination`), test_recap,
the `TensorScope.py` self-test, and this file.

1. **Three new QPainter diagrams in `tensorscope_diagrams.py`.** Each one takes ints,
   strings and caller-built arrays only, gets its copy from content, gets a
   `_FIGURE_WIDTHS` entry, and is added to `DIAGRAMS` and to `gallery()` in both themes.
   - `PipelineStrip(stages=[(key, title, shape_text)])` emits `stageClicked(str)`; the
     notebook wires it to `self.go_to`.
   - `LayerDepthView(matrix L×P, layer_labels, key_labels, typed, highlight_layer)`: one
     row per layer, one cell per key. Typed columns are emphasised and the highlighted
     row is outlined. Hovering shows the exact float64 head-mean, through a new `_Canvas`
     mouse-move → `Diagram.tooltip_at()` hook.
   - `ScoreDotPlot(scores, labels, selected)`: the top-10 logits on a raw score axis,
     labelled "score (logit)". Never percentages.
2. **Level 0** (the rebuilt `_destination` card):
   - The prompt as chips, using `display_spelling` and faded template chips, with the
     deciding (final) position marked.
   - The answer excerpt, as today.
   - The dot plot. The values are OBSERVED (edge); the ranking and the top-two margin are
     DERIVED (badge).
   - Degrade by capability:
     - Schema 2 (no logits): `LOGITS_UNAVAILABLE` in place of the plot, plus the known
       first token.
     - Schema 3 (logits, no trace): label by token ID, with a content note that the
       spellings were not recorded.
     - Schema 4: spellings from `generation_trace[0].top_candidates`.
3. **Level 1** (below Level 0):
   - The pipeline strip with this run's real shapes: `IDs [P] → [P × hidden] → N × layer
     → [vocab] → token`. In schema 2 the vocab size reads "not recorded".
   - The depth view: the head-mean `attention_weights` row for the deciding position,
     over all keys, one row per layer, with a DERIVED badge. Add a builder
     `depth_rows(ctx)` in operations that generalises `layer_summary_rows`.
   - Highlight the layer whose head-mean row puts the most total weight on the typed
     positions. State the selection rule in the copy and badge the value DERIVED. With no
     bands there is no highlight, and a fallback line says why.
   - The sink note applies here too (head-mean, via `sink_callout(averaged=True)`), and
     this section then needs `WEIGHTS_NOT_PROBABILITIES` beside any percentage.
4. **Tiers.** Add `OVERVIEW_TIERS = (OBSERVED, DERIVED, CONCEPTUAL)` in content. The tier
   test checks the preface against it and the section body against op 1's declaration.
   Op 1's `tiers` stays unchanged.
5. **Tests.**
   - DiagramTests for the three widgets: both themes, `describe()`, empty and degenerate
     input, hover returns the exact digits, and a click emits the right stage key.
   - SavedCaptureTests:
     - The outcome degrades correctly for each schema group. Select the groups by
       capability and assert each is non-empty.
     - The depth highlight equals an independently computed argmax for every run (layer
       23 on run 7).
     - Clicking a pipeline stage calls `go_to`.
     - The tier test covers the preface.
   - If the preface pushes `input` over the height bound, report the measured number and
     ask before raising anything.

**Phase 2 is complete** (`637fc16`), and every item of the plan above is implemented and
covered by passing tests:

- `tensorscope_content.py` — `OVERVIEW_TIERS`, the Level 0/Level 1 `NOTEBOOK_TEXT` captions
  and two `NOTEBOOK_TEXT_FIELDS` entries (`outcome_margin`, `map_depth_pick`).
  `map_depth_caption` uses `{final_token_text}`, since the depth view is at the deciding
  position. `map_depth_legend` was written but never referenced, and has been deleted:
  `LayerDepthView.describe()` already emits the same legend ("attention weight, averaged
  over heads (darker = more)"), so the copy was redundant rather than missing a caller.
- `tensorscope_diagrams.py` — the three diagrams (`PipelineStrip`, `LayerDepthView`,
  `ScoreDotPlot`): both themes, in `DIAGRAMS` and `gallery()`, `_FIGURE_WIDTHS` entries,
  `describe()`, hover tooltips, `stageClicked`. Unchanged since `59fb436`.
- `tensorscope_operations.py` — `depth_rows(ctx)` and `build_overview(ctx, on_stage)`.
- `tensorscope_notebook.py` — `_destination()` rebuilt: prompt chips + `build_overview`.
- `tensorscope_ui.py` — `QPushButton#prefaceChip` QSS with `[template]` / `[deciding]`.
- `test_recap.py` — the tier test is split (the preface filtered via
  `preface.isAncestorOf`), plus the DiagramTests for the three widgets and the
  SavedCaptureTests.

**What Phase 2 still owes:** screenshots via `screens/shoot.py`, shown to the user for the
OK that was always the gate before Phase 3. That OK has not been given — Phase 3 was
started anyway. The heights to quote when asking are in **Status** above.

**History note — read before trusting `git log` here.** The branch has a genuine
divergence that was merged at `d1e59e9`: `637fc16` (Phase 2, per the plan above) and
`672258a` + `3ff6a84` (an independent redo of the same scaffolding, then Phase 3) are
siblings off `59fb436`. Two commits therefore carry the same message, "Recap Phase 2
(in progress): Level 0/Level 1 scaffolding". The merge text-merged both Phase 2 efforts and
left **two** `build_overview` definitions in `tensorscope_operations.py`, in different
regions of the file; Python kept the last, so the surviving one is `637fc16`'s and the other
133 lines were dead. The duplicate has been deleted and the live behaviour is unchanged.
The discarded implementation is written around "the deciding position, not the followed
one", which suited `FOLLOW_DECIDING_POSITION = True`; since that flag is now `False` the
surviving one is also the better fit, so this is a recovery pointer rather than a
suggestion — `git show 672258a:tensorscope_operations.py`.

**Both of those commits were pushed with a red gate**, which is why this file's status had
drifted so far from reality. `3ff6a84` renamed `default_focus_position` to
`typed_focus_position` in content and updated the *import* in `TensorScope.py` but not its
four call sites, so `--self-test` died on a `NameError` before its first assertion; and
`637fc16` added a `LayerDepthView.describe()` test expecting `'layer 0'` against an
implementation that only ever emitted `'0'`. Both are fixed. **Run the gate before
committing — all three suites, under `QT_QPA_PLATFORM=offscreen`** — and update **Status**
above with what you actually measured.

Traps to keep in mind: writing a repo file from Python in text mode on Windows turns LF→CRLF
— use the Edit tool, not Write-from-Python. And `label()`/`measure_label()` style text
through `objectName`: every renamed label needs its own QSS rule.
