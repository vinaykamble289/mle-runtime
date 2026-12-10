"""MLE Runtime interactive demo: a small local web app on top of the real runtime.

    pip install --pre "mle-runtime[sklearn,security]"
    python web/demo/app.py            # then open http://127.0.0.1:8765

Everything runs on your machine. On startup the app trains a few scikit-learn models, exports
them to signed .mle files and serves a UI where you can:

* run predictions with the native engine and compare them with scikit-learn's output;
* inspect any .mle file (header, sections, graph, metadata) without executing it;
* upload your own .mle file. It is handled as untrusted input, exactly like `mle.load`;
* benchmark latency;
* flip a byte in a copy of the model and watch the loader reject it.

It uses only the Python standard library besides mle_runtime, NumPy and scikit-learn, and it
listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import mle_runtime as mle
from mle_runtime.errors import MLEError

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 64 << 20          # 64 MiB
MAX_ROWS = 10_000
WORKDIR = Path(tempfile.mkdtemp(prefix="mle-demo-"))
MODELS: dict[str, dict] = {}   # id -> {"path", "title", "framework_model" (optional), ...}
PUBLIC_KEY: bytes | None = None


# ---------------------------------------------------------------- sample models

def build_samples() -> None:
    global PUBLIC_KEY
    try:
        from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("scikit-learn is not installed: sample models are unavailable (uploads still work).")
        return
    try:
        from mle_runtime.security import generate_keypair
        private_key, PUBLIC_KEY = generate_keypair()
    except Exception:  # cryptography not installed: export unsigned
        private_key = None

    specs = [
        ("iris", "Iris species: StandardScaler + LogisticRegression", load_iris(),
         lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("cancer", "Breast-cancer diagnosis: HistGradientBoostingClassifier", load_breast_cancer(),
         lambda: HistGradientBoostingClassifier(max_iter=100, random_state=0)),
        ("diabetes", "Diabetes progression: RandomForestRegressor (100 trees)", load_diabetes(),
         lambda: RandomForestRegressor(n_estimators=100, random_state=0)),
    ]
    for key, title, ds, make in specs:
        X, y = ds.data, ds.target
        model = make().fit(X, y)
        path = WORKDIR / f"{key}.mle"
        t0 = time.perf_counter()
        info = mle.export(model, path, example_inputs=X[:200], signing_key=private_key)
        names = [str(n) for n in getattr(ds, "feature_names", [])] or [f"x{i}" for i in range(X.shape[1])]
        MODELS[key] = {
            "id": key, "title": title, "path": path, "framework_model": model,
            "feature_names": names, "examples": X[:5].tolist(),
            "target_names": [str(t) for t in getattr(ds, "target_names", [])] or None,
            "export_ms": round((time.perf_counter() - t0) * 1000, 1),
            "parity": info.get("validation", {}).get("passed"), "signed": private_key is not None,
        }
        print(f"  exported {key}: {info['file_size_bytes']:,} bytes, parity passed: {MODELS[key]['parity']}")


# ---------------------------------------------------------------- helpers

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if np.isfinite(f) else str(f)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    if isinstance(o, (bytes, bytearray)):
        return o.hex()
    if isinstance(o, Path):
        return o.name
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def parse_rows(text: str) -> np.ndarray:
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([float(v) if v.strip().lower() not in ("", "nan") else np.nan
                     for v in line.replace(";", ",").replace("\t", ",").split(",")])
    if not rows:
        raise ValueError("enter at least one row of comma-separated numbers")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"at most {MAX_ROWS} rows")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("every row must have the same number of values")
    return np.asarray(rows, dtype=np.float64)


def model_summary(m: dict) -> dict:
    with mle.load(m["path"]) as s:
        meta = s.metadata
        return {
            "id": m["id"], "title": m["title"], "framework": meta.framework, "model_type": meta.model_type,
            "task": meta.task, "methods": sorted(meta.methods) or ["run"], "n_features": s.inputs[0]["shape"][-1],
            "feature_names": m.get("feature_names") or meta.feature_names, "examples": m.get("examples"),
            "classes": jsonable(meta.classes) if meta.classes is not None else None,
            "target_names": m.get("target_names"), "file_size_bytes": Path(m["path"]).stat().st_size,
            "signed": m.get("signed", False), "uploaded": m.get("uploaded", False),
            "has_framework_model": m.get("framework_model") is not None, "parity": m.get("parity"),
            "kernel_isa": s.kernel_isa, "provider": s.provider,
        }


# ---------------------------------------------------------------- API handlers

def api_info(_):
    return {"system": mle.get_system_info(), "models": [model_summary(m) for m in MODELS.values()]}


def api_predict(body):
    m = MODELS[body["model"]]
    X = parse_rows(body["rows"])
    method = body.get("method") or "predict"
    with mle.load(m["path"]) as s:
        t0 = time.perf_counter()
        if method == "run":  # raw graph (e.g. converted from ONNX): first output of the graph
            out = s.run(None, {s.inputs[0]["name"]: X.astype(s.inputs[0]["dtype"], copy=False)})[0]
        elif method in s.metadata.methods:
            out = getattr(s, method)(X)
        else:
            raise ValueError(f"this model has no method {method!r}")
        ms = (time.perf_counter() - t0) * 1000
    res = {"method": method, "rows": len(X), "output": jsonable(out), "latency_ms": round(ms, 4)}
    fw = m.get("framework_model")
    if fw is not None and hasattr(fw, method):
        t0 = time.perf_counter()
        ref = getattr(fw, method)(X)
        res["framework_latency_ms"] = round((time.perf_counter() - t0) * 1000, 4)
        res["framework_output"] = jsonable(ref)
        if np.issubdtype(np.asarray(ref).dtype, np.number):
            diff = np.abs(np.asarray(out, dtype=np.float64) - np.asarray(ref, dtype=np.float64))
            res["max_abs_diff"] = float(np.nanmax(diff)) if diff.size else 0.0
        else:
            res["identical"] = bool(np.array_equal(np.asarray(out), np.asarray(ref)))
    return res


def api_inspect(body):
    m = MODELS[body["model"]]
    info = mle.inspect(m["path"])
    info["validate"] = mle.validate(m["path"], public_key=PUBLIC_KEY if m.get("signed") else None)
    return jsonable(info)


def api_benchmark(body):
    m = MODELS[body["model"]]
    batch = int(body.get("batch", 1))
    if not 1 <= batch <= MAX_ROWS:
        raise ValueError(f"batch must be between 1 and {MAX_ROWS}")
    with mle.load(m["path"]) as s:
        n = s.inputs[0]["shape"][-1]
        rng = np.random.default_rng(0)
        base = np.asarray(m["examples"], dtype=np.float64) if m.get("examples") else rng.normal(size=(5, n))
        X = base[rng.integers(0, len(base), size=batch)] * rng.normal(1.0, 0.01, size=(batch, n))
        methods = s.metadata.methods
        method = "predict_proba" if "predict_proba" in methods else ("predict" if "predict" in methods else None)
        X = X.astype(s.inputs[0]["dtype"], copy=False)
        r = s.benchmark(X, runs=200 if batch <= 100 else 30, method=method)
        method = method or "run"
    res = {"mle": r.to_dict(), "method": method}
    fw = m.get("framework_model")
    if fw is not None and hasattr(fw, method):
        f = getattr(fw, method)
        for _ in range(5):
            f(X)
        times = []
        for _ in range(200 if batch <= 100 else 30):
            t0 = time.perf_counter()
            f(X)
            times.append((time.perf_counter() - t0) * 1000)
        res["framework"] = {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    return res


def api_tamper(body):
    """Flip one byte in a *copy* of the model and try to load it."""
    m = MODELS[body["model"]]
    data = bytearray(Path(m["path"]).read_bytes())
    offset = int(body.get("offset", len(data) // 2)) % len(data)
    data[offset] ^= 0x01
    p = WORKDIR / f"tampered-{uuid.uuid4().hex[:8]}.mle"
    p.write_bytes(data)
    try:
        with mle.load(p):
            outcome = {"rejected": False, "message": "loaded (this should not happen)"}
    except MLEError as e:
        outcome = {"rejected": True, "error_type": type(e).__name__, "message": str(e)}
    finally:
        p.unlink(missing_ok=True)
    return {"offset": offset, "file_size": len(data), **outcome}


def api_upload(raw: bytes, filename: str):
    if not raw:
        raise ValueError("empty upload")
    key = "upload-" + uuid.uuid4().hex[:8]
    p = WORKDIR / f"{key}.mle"
    p.write_bytes(raw)
    try:
        with mle.load(p) as s:
            n = s.inputs[0]["shape"][-1]
            names = s.metadata.feature_names
    except Exception:
        p.unlink(missing_ok=True)
        raise
    MODELS[key] = {"id": key, "title": f"Uploaded: {Path(filename).name[:80]}", "path": p, "uploaded": True,
                   "feature_names": names or [f"x{i}" for i in range(int(n) if isinstance(n, int) else 0)]}
    return model_summary(MODELS[key])


ROUTES = {"/api/predict": api_predict, "/api/inspect": api_inspect, "/api/benchmark": api_benchmark,
          "/api/tamper": api_tamper}


# ---------------------------------------------------------------- HTTP server

class Handler(BaseHTTPRequestHandler):
    server_version = "mle-demo"

    def log_message(self, fmt, *args):  # quieter console
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("  " + fmt % args + "\n")

    def _send(self, status: int, body: bytes, ctype: str):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/assets/style.css":
            self._send(200, (HERE.parent / "assets" / "style.css").read_bytes(), "text/css; charset=utf-8")
        elif self.path == "/api/info":
            self._run(api_info, None)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            self._json(413, {"error": f"request larger than {MAX_UPLOAD >> 20} MiB"})
            return
        raw = self.rfile.read(length)
        if self.path == "/api/upload":
            self._run(lambda _: api_upload(raw, self.headers.get("X-Filename", "model.mle")), None)
            return
        handler = ROUTES.get(self.path)
        if handler is None:
            self._json(404, {"error": "not found"})
            return
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON"})
            return
        if "model" in body and body["model"] not in MODELS:
            self._json(404, {"error": "unknown model"})
            return
        self._run(handler, body)

    def _run(self, fn, body):
        try:
            self._json(200, fn(body))
        except (MLEError, ValueError, TypeError, KeyError) as e:
            self._json(400, {"error": str(e).replace(str(WORKDIR), "<demo>"), "error_type": type(e).__name__})
        except Exception as e:  # report, never hide
            traceback.print_exc()
            self._json(500, {"error": str(e), "error_type": type(e).__name__})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    print(f"mle-runtime {mle.__version__}; working directory {WORKDIR}")
    build_samples()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Demo running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        shutil.rmtree(WORKDIR, ignore_errors=True)


if __name__ == "__main__":
    main()
