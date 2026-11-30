# Capture, verification and the run database

> Read before touching ModelCapture, CaptureAttention, the gates, RunCapture, the tensor set, the saved-run fixture or model support.
> Moved verbatim out of CLAUDE.md so it is read on demand rather than loaded into
> every session. CLAUDE.md is the index; where this file and CLAUDE.md disagree, ask.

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

If you change the captured set, four tables in `tensorscope_content` move together:
`TENSOR_LABELS`, `TENSOR_EXPLANATIONS`, `TENSOR_SYMBOLS` (the symbol the tensor is written
as) and `VARIABLE_ROLES` (its one-line purpose, which is what the variable panel shows at a
glance). `--self-test` asserts `REQUIRED_LAYER_TENSORS ⊆ TENSOR_SYMBOLS`, and asserts
exact key parity in *both* directions for `TENSOR_LABELS`↔`TENSOR_EXPLANATIONS` and
`TENSOR_SYMBOLS`↔`VARIABLE_ROLES` — so a new tensor cannot reach a variable chip unnamed or
a panel unexplained, and copy for a deleted tensor cannot linger.

`TENSOR_SYMBOLS` carries one key that is not a stored tensor name: `layer_input`, written
`X`. A layer's input really is captured, just addressed differently — it is the embedding
output at layer 0 and the previous layer's own output at every later layer — and
`VariableRegistry._captured_array` resolves it and says which of the two it handed you.
That is reading a capture, not reconstructing one, and it is the only indirection of its
kind.

Beyond the per-layer set, `RunCapture.logits` holds the prefill logits row for the final
prompt position — the vector that chose the first generated token. It is stored, not
derived, and `validate()` requires `logits.argmax() == token_ids[0]` when present so a real
score list can never be shown next to the wrong word. It is optional purely for
back-compatibility: runs saved under schema 2 have none, and the recap degrades to a notice
rather than refusing them.

`MAX_CAPTURE_TOKENS = 256` bounds the prompt, because attention tensors grow with the
square of prompt length.

### The shipped database has three capability tiers, and the tests need all three

`tensorscope_runs.sqlite3` is a test fixture as much as a history. Every piece of copy and
every section has to be true for the thinnest run in it, and `test_recap.py` selects those
runs **by capability rather than by id**, asserting each group is non-empty — so a database
that lost its old runs fails loudly instead of quietly dropping the degradation paths.

| Tier | Has | Lacks | What it exercises |
| --- | --- | --- | --- |
| schema 2 | all 36 layers × 11 tensors, both phases | `logits`, `generation_trace`, `stop_reason` | `LOGITS_UNAVAILABLE`, `TELEMETRY_UNAVAILABLE`, the unknown stop reason, an unrecorded vocabulary size |
| schema 3 | `logits` | `generation_trace`, `stop_reason` | per-token telemetry missing while the first token's vector is present |
| schema 4 | everything | — | the full path, including the EOS stopping decision |

One more thing that database is good for: its runs are not all the same size (14, 15 and 16
prompt positions; 48, 75 and 81 emitted tokens), which is what catches a count hardcoded to
the run someone happened to develop against. One response also ends in replacement
characters from a truncated multi-byte sequence, so it exercises rendering those as text.

Two degradation paths the saved runs do **not** reach, so don't assume they are covered:

- `ResponseTextView`'s unfaithful-spellings fallback to `TokenChipStrip`. All seven runs
  reassemble correctly, so the branch is reachable in principle and untested in practice.
  `test_token_span_selection_matches_the_recorded_candidates` asserts `is_faithful()`
  against an independently computed comparison rather than assuming the faithful branch, so
  it will follow whichever is real — but today that is always the faithful one.
- `PROMPT_SPAN_UNKNOWN`. `prompt_token_bands` resolves for all seven runs, so the "could not
  line your typed text up" notice never appears. Cover either of these with a synthetic
  fixture in `--self-test` if you touch them.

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
