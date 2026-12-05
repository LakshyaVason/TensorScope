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

(none yet)

## Needs human decision
(none yet)