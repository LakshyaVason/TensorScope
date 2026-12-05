# Cleanup progress log

Goal: remove code not required (dead functions/classes/constants, unreachable
branches, duplicate definitions from merges, commented-out code, unused imports,
stale scripts/files) without changing app behaviour, tests, or saved data.

Guided by the claude-mem code-review brief (this session's task). Each candidate
is proven unused across the whole repo (incl. string refs: getattr, objectName,
QSS `#name`, signals, setattr, importlib, tests, screens/shoot.py, scripts) before
removal. Doubtful items go to "Needs human decision".

## Baseline (before any change)
- HEAD: 6eb8ae0f9035946c007ac8eda7b2a38c0ee72823
- self-test: pass
- test_threading.py: 12/12 OK
- test_recap.py: 71 tests, 3 failures — all the known-red
  test_a_section_stays_a_readable_height_at_laptop_width (2692 > 2600 section;
  26992 > 24000 total). Expected, by agreement.
- tensorscope_runs.sqlite3 sha256: 682883d9385ab38b8fb12a73f7a79afb92bd31dabce9d9c0a2d027e4a3e21271
- nul.sqlite3 sha256: e75728076d8bee67600a86255a0b530ae9ec91c90b10a9e7c0d31ffd3f5041f4

## Gate rule
After every batch (≤5 removals): self-test, test_threading (12/12), test_recap
(only the 3 known failures). Record whether section heights changed. One commit
per batch. LF endings, line-scoped edits.

---

## Removals

### Batch 1 — commit 102f4db (`TensorScope.py`)
- `sample_text` (was L486): no callers. `numeric_sample` kept — the self-test asserts it.
- `HistoryDialog` (was L1452): defined, never constructed or referenced anywhere.
- Unused imports: `html`, `QComboBox`, `QFormLayout`, `QGridLayout`, `QSplitter`,
  `TENSOR_LABEL_BY_KEY`. (`masking_utils` import kept: it has `# noqa: F401` and is looked
  up by string via `_registry` at L891.)
- Evidence: grep across repo — `sample_text`/`HistoryDialog` only at their definitions;
  the Qt widgets and `html` only in QSS string literals or not at all; `TENSOR_LABEL_BY_KEY`
  only at its import line. External importers (`verify_capture.py`, `test_recap.py`,
  `test_threading.py`) don't import any removed name.
- Gate: self-test pass, test_threading 12/12, test_recap 71 tests / 3 failures (only the
  known-red `test_a_section_stays_a_readable_height_at_laptop_width`), section heights
  byte-identical to baseline (mix=2692, total=26992).

### Batch 2 — commit f20dd0e (5 files: import trimming)
- `tensorscope_notebook.py`: removed 23 unused imports — `np`, `approx`, `badge_row`,
  `badged`, `described_line`, `evidence_frame`, `measure_label`, `observed_line`,
  `replace_in`, `set_evidence`, `EVIDENCE_CONCEPTUAL`, `EVIDENCE_DERIVED`,
  `EVIDENCE_OBSERVED`, `LOGITS_UNAVAILABLE`, `OVERVIEW_TIERS`, `TYPED_BAND`,
  `WEIGHTS_NOT_PROBABILITIES`, `prompt_token_bands`, `depth_rows`, `sink_callout`,
  `LayerDepthView`, `PipelineStrip`, `ScoreDotPlot`. Kept `html` (used L226-229),
  `VariablePanel`/`VariableRegistry` (used in class bodies), `build_overview` (used L230).
  Each verified to appear exactly once (only on its import line) via whole-repo grep.
- `TensorScope.py`: removed `QDialog` (only in QSS string) and the 4 `tensorscope_views`
  imports (`NotebookView`, `RawTensorDialog`, `RawView`, `ReferenceView`) — unused here;
  the views are still imported by `tensorscope_ui.py` and `test_recap.py`.
- `tensorscope_diagrams.py`: removed `COLORS` (only on import line).
- `tensorscope_ui.py`: removed `COLORS` (only on import line; docstring mention at L79 kept).
- `tensorscope_variables.py`: removed `EVIDENCE_DERIVED` (only on import line).
- Evidence: whole-repo grep incl. string/getattr/objectName/dynamic refs; no `__all__`
  in these files. The scan's "dead definition" flags for `build_overview`, `ComputationRecap`,
  `GenerationDecision`, `display_spelling`, `what_we_know`, `learn_facts` were all per-file
  false positives — each is used elsewhere.
- Gate: self-test pass, test_threading 12/12, test_recap 71 tests / 3 failures (only the
  known-red), section heights byte-identical to baseline (mix=2692, total=26992).

### Batch 3 — commit 88bd8f4 (temp-file + empty-dir cleanup)
- Deleted my own analysis scripts and gate logs created this session:
  `_deadcode_scan.py`, `_refcheck.py`, `_totalrefs.py`, `recap_gate*.log`, `final_gate.log`
  (never committed; throwaway static scanners).
- Removed the empty, untracked `output/` directory (git never tracked it; no code references
  it — only venv/site-packages hits, which are unrelated).
- Nothing in the app, tests, or data touched.
- Final gate: self-test pass, test_threading 12/12, test_recap 71 tests / 3 failures (only the
  known-red `test_a_section_stays_a_readable_height_at_laptop_width`, sections 'scores' and
  'mix' plus total), section heights byte-identical to baseline (mix=2692, total=26992).

---

## Needs human decision
- 8 genuinely-unused imports in `test_recap.py` (lines 45-46, 49-54, 63-64):
  `AnnotatedValueRow`, `PROVENANCE_ABSENT`, `PROVENANCE_CAPTURED`, `PROVENANCE_DISPLAY`,
  `PROVENANCE_LEARNED`, `EquationRow`, `VariablePanel`, `VariableRegistry`. Each appears only
  on its import line (verified by whole-repo grep). Left in place because the task rules
  forbid touching tests ("Never touch tests", "Tests must not change").