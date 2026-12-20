"""Checks for the explainer prototype's read-only server.

    python test_explainer_server.py [DB ...]

Every tensor slice served over HTTP must equal the same slice of the array that
RunDatabase.load() returns, bit for bit, and the database files must be byte-identical
afterwards. Defaults to every database the server would open.
"""
import hashlib
import json
import random
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

import explainer_server as srv
from tensorscope_content import EXPLAINER_OPERATIONS, TENSOR_LABELS

PATHS = [Path(p) for p in sys.argv[1:]] or [p for p in (srv.app.DB_PATH, srv.app.APP_DIR / "explainer_runs.sqlite3") if p.is_file()]
del sys.argv[1:]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hashes = {p: digest(p) for p in PATHS}
        cls.server = srv.make_server(PATHS, 0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.db = [srv.ReadOnlyDatabase(p) for p in PATHS]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        for p, h in cls.hashes.items():
            assert digest(p) == h, f"{p} changed while being served"

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.read(), dict(r.headers)

    def slice(self, key, phase, layer, name, sel):
        body, headers = self.get(f"/api/runs/{key}/tensor?phase={phase}&layer={layer}&name={name}&sel={sel}")
        return np.frombuffer(body, dtype="<f4").reshape(json.loads(headers["X-Shape"]))

    def test_binds_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_slices_are_bit_exact(self):
        rng = random.Random(0)
        runs = json.loads(self.get("/api/runs")[0])
        self.assertTrue(runs)
        for run in runs:
            d, run_id = (int(x) for x in run["key"].split("-"))
            cap = self.db[d].load(run_id)
            summary = json.loads(self.get(f"/api/runs/{run['key']}")[0])
            dims = summary["dims"]
            self.assertEqual(dims["layers"], len(cap.layers))
            self.assertEqual(dims["heads"] % dims["kv_heads"], 0)
            for phase, layers in (("prefill", cap.layers), ("generated", cap.generated_layers)):
                for _ in range(6):
                    layer = rng.choice(sorted(layers))
                    t = layers[layer].tensors
                    h = rng.randrange(t["attention_scores"].shape[1])
                    i = rng.randrange(t["attention_scores"].shape[2])
                    for name, sel, index in (
                        ("attention_scores", f"0,{h},:,:", (0, h)),
                        ("attention_weights", f"0,{h},{i},:", (0, h, i)),
                        ("q_attended", f"0,{h},{i},:", (0, h, i)),
                        ("layer_output", f"0,{i},:", (0, i)),
                        ("k", f"0,{i},0:{dims['head_dim']}", (0, i, slice(0, dims["head_dim"]))),
                    ):
                        got = self.slice(run["key"], phase, layer, name, sel)
                        want = t[name][index]
                        self.assertTrue(np.array_equal(got, want, equal_nan=True), (run["key"], phase, layer, name, sel))
                        self.assertEqual(got.tobytes(), np.ascontiguousarray(want).astype("<f4").tobytes())
            emb = self.slice(run["key"], "prefill", -1, "embedding", "0,0,:")
            self.assertTrue(np.array_equal(emb, cap.embedding[0, 0]))

    def test_masked_scores_survive_transport(self):
        run = json.loads(self.get("/api/runs")[0])[0]
        got = self.slice(run["key"], "prefill", 0, "attention_scores", "0,0,0,:")
        self.assertTrue((got[1:] < -1e30).all(), "masked future keys must arrive as large negatives, not be clipped")

    def test_bad_selectors_are_refused(self):
        run = json.loads(self.get("/api/runs")[0])[0]["key"]
        for sel in ("0,0,0,0,0", "__import__", "0;1", "[0]"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.get(f"/api/runs/{run}/tensor?phase=prefill&layer=0&name=q&sel={sel}")
            self.assertEqual(ctx.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError):
            self.get(f"/api/runs/{run}/tensor?phase=prefill&layer=0&name=nope&sel=")

    def test_static_files_stay_inside_dist(self):
        import http.client  # raw request: urllib may normalise the ../ away before sending
        for path in ("/../../README.md", "/../../TensorScope.py"):
            conn = http.client.HTTPConnection(*self.server.server_address)
            conn.request("GET", path)
            self.assertEqual(conn.getresponse().status, 403, path)
            conn.close()

    def test_operation_copy_is_consistent(self):
        ids = [o["id"] for o in EXPLAINER_OPERATIONS]
        self.assertEqual(len(ids), len(set(ids)), "duplicate operation id")
        known = {k for k, _ in TENSOR_LABELS} | {"embedding", "logits"}
        for o in EXPLAINER_OPERATIONS:
            self.assertLessEqual(set(o["tensors"]), known, o["id"])
            for field in ("title", "enters", "does", "leaves", "why", "next", "tex", "deeper"):
                self.assertTrue(o[field].strip(), (o["id"], field))


if __name__ == "__main__":
    unittest.main(verbosity=2)
