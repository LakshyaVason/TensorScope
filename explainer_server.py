"""Local, read-only server for the TensorScope Explainer prototype.

    python explainer_server.py [--db PATH ...] [--port 8765] [--no-browser]

Serves explainer/dist and a small API over saved runs. Every run goes through
RunDatabase.load(), so RunCapture.validate() gates what the browser can see.
Databases are opened with SQLite mode=ro; nothing is ever written.
Bound to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import functools
import json
import mimetypes
import re
import sqlite3
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import sys
import types

import numpy as np


def _import_capture_core():
    """Import TensorScope for its capture/persistence classes only.

    shortcut: on main as of 2026-12-19 tensorscope_views imports LEARN_STAGE_INDEX, which
    tensorscope_content no longer defines, so `import TensorScope` fails before reaching the
    app.  The explainer needs none of the PyQt recap, so on that ImportError it stubs the two
    UI modules and retries.  Remove once the PyQt views import cleanly again.
    """
    try:
        import TensorScope
        return TensorScope
    except ImportError as exc:
        print(f"note: PyQt recap modules do not import ({exc}); loading capture core without them")
        views = types.ModuleType("tensorscope_views")
        views.InternalsView = views.LessonView = views.RawView = object
        ui = types.ModuleType("tensorscope_ui")
        ui.ComputationRecap = type("ComputationRecap", (), {})
        sys.modules.update(tensorscope_views=views, tensorscope_ui=ui)
        import TensorScope
        return TensorScope


app = _import_capture_core()
from tensorscope_content import EXPLAINER_OPERATIONS, EVIDENCE_KINDS  # noqa: E402

HOST = "127.0.0.1"
DIST = Path(__file__).resolve().parent / "explainer" / "dist"
_INDEX = re.compile(r"^-?\d+$|^:$|^-?\d*:-?\d*$")


class ReadOnlyDatabase(app.RunDatabase):
    """Same pattern as test_recap.py: no _setup() writes, mode=ro connections."""

    def _setup(self):
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def connect(self):
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection


def parse_selector(text: str, ndim: int) -> tuple:
    """'0,5,:,2:9' -> numpy basic index. Only ints and slices; nothing that copies data oddly."""
    parts = text.split(",") if text else []
    if len(parts) > ndim or not all(_INDEX.match(p.strip()) for p in parts):
        raise ValueError(f"bad selector {text!r} for {ndim}-d tensor")
    index = []
    for part in (p.strip() for p in parts):
        if ":" in part:
            start, stop = part.split(":")
            index.append(slice(int(start) if start else None, int(stop) if stop else None))
        else:
            index.append(int(part))
    return tuple(index)


@functools.lru_cache(maxsize=4)
def architecture(model_id: str) -> dict:
    """Module structure of the model class, read on the meta device from the local cache.

    Arrays reveal widths but not whether QK-norm exists or what the MLP is made of.  This
    allocates no weights and never touches the network; if the config is not cached the
    UI says the detail is unavailable instead of guessing.
    """
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        config = AutoConfig.from_pretrained(model_id, local_files_only=True)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
        layer = model.model.layers[0]
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception as exc:  # absent from cache, unknown architecture, offline
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    attention = layer.self_attn
    return {
        "available": True,
        "model_type": config.model_type,
        "qk_norm": hasattr(attention, "q_norm") and hasattr(attention, "k_norm"),
        "norm_class": type(layer.input_layernorm).__name__,
        "final_norm_class": type(model.model.norm).__name__,
        "mlp_modules": [name for name, _ in layer.mlp.named_children()],
        "hidden_act": getattr(config, "hidden_act", None),
        "rms_norm_eps": getattr(config, "rms_norm_eps", None),
        "rope_theta": getattr(config, "rope_theta", None) or
                      (getattr(config, "rope_parameters", None) or {}).get("rope_theta"),
        "intermediate_size": getattr(config, "intermediate_size", None),
        "tokenizer": tokenizer,
    }


def token_view(tokenizer, ids: list[int], prompt: str | None) -> list[dict]:
    """Readable text per token plus its role: special, chat-template, or the user's text."""
    if tokenizer is None:
        return [{"id": i, "text": None, "role": "unknown"} for i in ids]
    special = set(tokenizer.all_special_ids) | {
        i for i, t in tokenizer.added_tokens_decoder.items() if t.special}
    texts = [tokenizer.decode([i]) for i in ids]
    rest = "template" if prompt is not None else "generated"
    roles = ["special" if i in special else rest for i in ids]
    if prompt:
        full = tokenizer.decode(ids)
        start = full.rfind(prompt)
        if start >= 0:
            encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
            if list(encoded["input_ids"]) == list(ids):  # offsets only trusted if re-tokenization is exact
                end = start + len(prompt)
                for n, (a, b) in enumerate(encoded["offset_mapping"]):
                    if roles[n] != "special" and a < end and b > start:
                        roles[n] = "user"
    return [{"id": i, "text": t, "role": r} for i, t, r in zip(ids, texts, roles)]


class Store:
    def __init__(self, paths: list[Path]):
        self.databases = [ReadOnlyDatabase(p) for p in paths]
        self._lock = threading.Lock()

    def runs(self) -> list[dict]:
        out = []
        for d, db in enumerate(self.databases):
            with closing(db.connect()) as c:
                for row in c.execute("SELECT id, created_at, prompt, response, metadata_json FROM runs ORDER BY id DESC"):
                    meta = json.loads(row["metadata_json"])
                    out.append({"key": f"{d}-{row['id']}", "db": db.path.name, "id": row["id"],
                                "created": row["created_at"], "prompt": row["prompt"],
                                "response": row["response"], "model": meta.get("model"),
                                "schema": meta.get("schema_version")})
        return out

    @functools.lru_cache(maxsize=2)
    def load(self, key: str) -> app.RunCapture:
        d, run_id = (int(x) for x in key.split("-"))
        return self.databases[d].load(run_id)  # validate() runs inside

    def capture(self, key: str) -> app.RunCapture:
        with self._lock:
            return self.load(key)

    def summary(self, key: str) -> dict:
        cap = self.capture(key)
        layer0 = cap.layers[min(cap.layers)].tensors
        head_dim = int(layer0["q_attended"].shape[-1])
        n_heads = int(layer0["q_attended"].shape[1])
        n_kv = int(layer0["k"].shape[-1]) // head_dim
        arch = architecture(cap.metadata.get("model", ""))
        tok = arch.get("tokenizer")
        public_arch = {k: v for k, v in arch.items() if k != "tokenizer"}
        m = cap.metadata
        return {
            "key": key, "prompt": cap.prompt, "response": cap.response,
            "prompt_tokens": token_view(tok, cap.prompt_token_ids, cap.prompt),
            "generated_tokens": token_view(tok, cap.token_ids, None),
            "dims": {"layers": len(cap.layers), "hidden": int(cap.embedding.shape[-1]),
                     "heads": n_heads, "kv_heads": n_kv, "head_dim": head_dim,
                     "q_width": int(layer0["q"].shape[-1]), "kv_width": int(layer0["k"].shape[-1]),
                     "prompt_len": len(cap.prompt_token_ids),
                     "vocab": None if cap.logits is None else int(cap.logits.shape[-1])},
            "architecture": public_arch,
            "verification": {k: m.get(k) for k in (
                "capture_source", "faithful_to_upstream_eager", "attention_calls",
                "attention_calls_verified", "logits_match_stock_eager",
                "logits_max_abs_diff_vs_stock_eager", "model", "backend", "torch",
                "weight_dtype", "schema_version", "decoding", "stop_reason")},
            "has_logits": cap.logits is not None,
            "trace": [{"step": d.step, "id": d.selected_token_id, "logit": d.selected_logit,
                       "attested": d.attested, "top": d.top_candidates}
                      for d in cap.generation_trace],
        }

    def tensor(self, key: str, phase: str, layer: int, name: str, selector: str) -> np.ndarray:
        cap = self.capture(key)
        if layer == -1:
            sources = {"prefill": {"embedding": cap.embedding, "logits": cap.logits},
                       "generated": {"embedding": cap.generated_embedding}}[phase]
        else:
            sources = {"prefill": cap.layers, "generated": cap.generated_layers}[phase][layer].tensors
        array = sources.get(name)
        if array is None:
            raise KeyError(f"{phase}/{layer}/{name} is not in this capture")
        if array.dtype != np.float32:
            raise TypeError(f"{name} is {array.dtype}; the prototype transports float32 only and will not cast")
        return array, np.ascontiguousarray(array[parse_selector(selector, array.ndim)])


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body: bytes, ctype: str, headers: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, value, status=HTTPStatus.OK):
            self.send(status, json.dumps(value).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            parts = [p for p in url.path.split("/") if p]
            try:
                if parts[:2] == ["api", "runs"] and len(parts) == 2:
                    return self.json(store.runs())
                if parts[:2] == ["api", "runs"] and len(parts) == 3:
                    return self.json(store.summary(parts[2]))
                if parts[:2] == ["api", "runs"] and parts[3:] == ["tensor"]:
                    source, data = store.tensor(parts[2], q.get("phase", "prefill"),
                                                int(q.get("layer", "0")), q.get("name", ""),
                                                q.get("sel", ""))
                    return self.send(HTTPStatus.OK, data.astype("<f4", copy=False).tobytes(),
                                     "application/octet-stream",
                                     {"X-Shape": json.dumps(list(data.shape)),
                                      "X-Source-Shape": json.dumps(list(source.shape))})
                if parts == ["api", "content"]:
                    return self.json({"operations": EXPLAINER_OPERATIONS,
                                      "evidence": {k: {"label": a, "text": b} for k, (a, b) in EVIDENCE_KINDS.items()}})
                if parts and parts[0] == "api":
                    return self.json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                # static
                target = (DIST / url.path.lstrip("/")).resolve()
                if url.path in ("", "/") or not target.is_file():
                    target = DIST / "index.html"
                if DIST.resolve() not in target.parents and target != DIST / "index.html":
                    return self.json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
                if not target.is_file():
                    return self.send(HTTPStatus.NOT_FOUND, b"Run: npm --prefix explainer run build", "text/plain")
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                return self.send(HTTPStatus.OK, target.read_bytes(), ctype, {"Cache-Control": "no-cache"})
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                return self.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except app.CaptureProtocolError as exc:
                return self.json({"error": f"run refused by validation: {exc}"}, HTTPStatus.UNPROCESSABLE_ENTITY)

    return Handler


def make_server(paths: list[Path], port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((HOST, port), make_handler(Store(paths)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", action="append", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    paths = args.db or [p for p in (app.DB_PATH, app.APP_DIR / "explainer_runs.sqlite3") if p.is_file()]
    server = make_server(paths, args.port)
    url = f"http://{HOST}:{args.port}/"
    print(f"TensorScope Explainer on {url}  (databases: {', '.join(str(p) for p in paths)}; read-only)")
    if not args.no_browser:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
