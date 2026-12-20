"""Capture one real run into a separate database for the explainer prototype.

    python capture_fixture.py ["prompt"] [--model Qwen/Qwen3-4B] [--db explainer_runs.sqlite3]

Uses the unchanged ModelCapture, so all three verification gates run; the main
tensorscope_runs.sqlite3 is never opened.
"""
import argparse
from pathlib import Path

from explainer_server import app

DEFAULT_MODEL_ID, ModelCapture, RunDatabase = app.DEFAULT_MODEL_ID, app.ModelCapture, app.RunDatabase

parser = argparse.ArgumentParser()
parser.add_argument("prompt", nargs="?", default="The cat sat beside the other cat.")
parser.add_argument("--model", default=DEFAULT_MODEL_ID)
parser.add_argument("--db", default="explainer_runs.sqlite3")
parser.add_argument("--max-new-tokens", type=int, default=48)
args = parser.parse_args()

capture = ModelCapture(args.model)
capture.load(print)
run = capture.generate(args.prompt, max_new_tokens=args.max_new_tokens)
run_id = RunDatabase(Path(args.db)).save(run)
print(f"saved run {run_id} to {args.db}: {run.prompt!r} -> {run.response!r}")
print({k: run.metadata[k] for k in ("faithful_to_upstream_eager", "logits_match_stock_eager",
                                     "logits_max_abs_diff_vs_stock_eager", "attention_calls_verified")})
