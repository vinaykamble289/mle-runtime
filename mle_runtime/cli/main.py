"""``mle`` command-line interface.

Exit codes: 0 success, 1 runtime/validation failure, 2 usage error,
3 unsupported model/format, 4 integrity or signature failure, 5 missing dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_UNSUPPORTED, EXIT_INTEGRITY, EXIT_DEPENDENCY = 0, 1, 2, 3, 4, 5


def _emit(obj: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=_json_default))
        return
    _pretty(obj)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def _pretty(obj: Any, indent: int = 0) -> None:
    pad = "  " * indent
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v and not all(isinstance(x, (str, int, float)) for x in
                                                             (v if isinstance(v, list) else [])):
                print(f"{pad}{k}:")
                _pretty(v, indent + 1)
            elif isinstance(v, list):
                print(f"{pad}{k}: {', '.join(map(str, v))}")
            else:
                print(f"{pad}{k}: {v}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                _pretty(item, indent)
                print()
            else:
                print(f"{pad}- {item}")
    else:
        print(f"{pad}{obj}")


def _load_array(path: str) -> np.ndarray:
    low = path.lower()
    if low.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.keys())
            if len(keys) != 1:
                raise ValueError(f"{path}: expected exactly one array, found {keys}")
            return z[keys[0]]
    if low.endswith((".csv", ".txt")):
        return np.loadtxt(path, delimiter="," if low.endswith(".csv") else None, ndmin=2)
    raise ValueError(f"unsupported input file '{path}' (use .npy, .npz or .csv)")


def _input_for(sess, args) -> np.ndarray:
    if args.input:
        return _load_array(args.input)
    spec = sess.inputs[0]
    dims = [d if isinstance(d, int) and d > 0 else None for d in spec["shape"]]
    if any(d is None for d in dims[1:]):
        raise ValueError("model input has dynamic non-batch dimensions; pass --input")
    shape = [args.batch_size] + [int(d) for d in dims[1:]]
    rng = np.random.default_rng(args.seed)
    return rng.standard_normal(shape).astype(np.dtype(spec["dtype"]))


# ----------------------------------------------------------------- commands
def cmd_info(args) -> int:
    import mle_runtime as mle
    _emit(mle.get_system_info(), args.json)
    return EXIT_OK


def cmd_doctor(args) -> int:
    import mle_runtime as mle
    from mle_runtime import _native
    checks: List[Dict[str, Any]] = []
    checks.append({"check": "native extension", "ok": _native.available(),
                   "detail": "loaded" if _native.available() else _native.import_error()})
    if _native.available():
        core = _native.core()
        checks.append({"check": "native version matches package", "ok": core.__version__ == mle.__version__,
                       "detail": f"native {core.__version__}, package {mle.__version__}"})
        try:
            _self_test()
            checks.append({"check": "end-to-end self test (write, load, run native and reference)", "ok": True,
                           "detail": "outputs identical"})
        except Exception as e:  # report, do not hide
            checks.append({"check": "end-to-end self test", "ok": False, "detail": f"{type(e).__name__}: {e}"})
    for fw in mle.supported_frameworks():
        checks.append({"check": f"adapter {fw['framework']}", "ok": True,
                       "detail": f"installed {fw['installed_version']}" if fw["installed_version"]
                       else f"not installed (pip install mle-runtime[{fw['install_extra']}])"})
    try:
        import cryptography  # noqa: F401
        checks.append({"check": "signing support (cryptography)", "ok": True, "detail": "available"})
    except ImportError:
        checks.append({"check": "signing support (cryptography)", "ok": True,
                       "detail": "not installed (pip install mle-runtime[security])"})
    ok = all(c["ok"] for c in checks)
    if args.json:
        _emit({"ok": ok, "checks": checks}, True)
    else:
        for c in checks:
            print(f"[{'ok' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}")
    return EXIT_OK if ok else EXIT_FAIL


def _self_test() -> None:
    import tempfile
    from mle_runtime import load
    from mle_runtime.format import write_model
    from mle_runtime.ir.graph import GraphBuilder
    b = GraphBuilder()
    x = b.input("X", "float64", ["N", 3])
    w = b.const(np.array([[1.0, -2.0], [0.5, 0.25], [3.0, 1.0]]), "w")
    y = b.op("Softmax", [b.op("MatMul", [x, w])], axis=1)
    b.rename(y, "y")
    b.output("y", "float64", ["N", 2])
    X = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "selftest.mle")
        write_model(p, b.graph, {"task": "graph"})
        with load(p, provider="cpu") as s1, load(p, provider="reference") as s2:
            a, r = s1.run(None, {"X": X})[0], s2.run(None, {"X": X})[0]
    if not np.allclose(a, r, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"native and reference results differ: {a} vs {r}")


def cmd_providers(args) -> int:
    import mle_runtime as mle
    _emit(mle.available_providers(), args.json)
    return EXIT_OK


def cmd_frameworks(args) -> int:
    import mle_runtime as mle
    _emit(mle.supported_frameworks(), args.json)
    return EXIT_OK


def cmd_inspect(args) -> int:
    import mle_runtime as mle
    info = mle.inspect(args.model)
    if not args.metadata and "metadata" in info and not args.json:
        info = {k: v for k, v in info.items() if k != "metadata"}
    _emit(info, args.json)
    return EXIT_OK


def cmd_validate(args) -> int:
    import mle_runtime as mle
    key = _read_key(args.public_key) if args.public_key else None
    _emit(mle.validate(args.model, public_key=key), args.json)
    return EXIT_OK


def _read_key(path: str) -> bytes:
    data = open(path, "rb").read()
    if len(data) == 32:
        return data
    txt = data.decode("ascii", "strict").strip()
    raw = bytes.fromhex(txt)
    if len(raw) != 32:
        raise ValueError(f"{path}: expected a 32-byte Ed25519 public key (raw or hex)")
    return raw


def cmd_run(args) -> int:
    import mle_runtime as mle
    with mle.load(args.model, provider=args.provider, num_threads=args.threads) as sess:
        X = _input_for(sess, args)
        if args.method:
            out = {args.method: getattr(sess, args.method)(X)}
        else:
            outs = sess.run(None, {sess.inputs[0]["name"]: X})
            out = {spec["name"]: o for spec, o in zip(sess.outputs, outs)}
    if args.output:
        if len(out) == 1:
            np.save(args.output, next(iter(out.values())))
        else:
            np.savez(args.output, **out)
        _emit({"saved": args.output, "outputs": {k: list(v.shape) for k, v in out.items()}}, args.json)
    else:
        _emit({k: v for k, v in out.items()}, args.json)
    return EXIT_OK


def cmd_benchmark(args) -> int:
    import mle_runtime as mle
    with mle.load(args.model, provider=args.provider, num_threads=args.threads,
                  force_scalar=args.scalar) as sess:
        X = _input_for(sess, args)
        r = sess.benchmark(X if args.method else {sess.inputs[0]["name"]: X}, runs=args.runs, warmup=args.warmup,
                           method=args.method)
    _emit(r.to_dict(), args.json)
    return EXIT_OK


def cmd_compare(args) -> int:
    """Differential test: native provider vs reference interpreter on the same inputs."""
    import mle_runtime as mle
    from mle_runtime.diagnostics.parity import error_stats
    with mle.load(args.model, provider="cpu") as a, mle.load(args.model, provider="reference") as b:
        X = _input_for(a, args)
        feeds = {a.inputs[0]["name"]: X}
        oa, ob = a.run(None, feeds), b.run(None, feeds)
        report = {"rtol": args.rtol, "atol": args.atol, "outputs": {}, "passed": True}
        for spec, x, y in zip(a.outputs, oa, ob):
            st = error_stats(y, x)
            ok = "shape_mismatch" not in st and bool(np.allclose(x, y, rtol=args.rtol, atol=args.atol, equal_nan=True))
            st["within_tolerance"] = ok
            report["outputs"][spec["name"]] = st
            report["passed"] &= ok
    _emit(report, args.json)
    return EXIT_OK if report["passed"] else EXIT_FAIL


def cmd_convert(args) -> int:
    import mle_runtime as mle
    key = open(args.sign_key, "rb").read() if args.sign_key else None
    info = mle.convert(args.source, args.output, optimization_level=args.optimize, compress=args.compress,
                       signing_key=key)
    _emit(info, args.json)
    return EXIT_OK


def cmd_export(args) -> int:
    """Export a pickled/joblib model file. Requires --trust-pickle (unpickling runs code)."""
    import mle_runtime as mle
    from mle_runtime.migrate import PICKLE_WARNING
    if not args.trust_pickle:
        print(f"error: {args.source} would have to be unpickled. {PICKLE_WARNING} Re-run with --trust-pickle "
              "if you trust it, or call mle_runtime.export(model, ...) from Python.", file=sys.stderr)
        return EXIT_USAGE
    print(f"warning: {PICKLE_WARNING}", file=sys.stderr)
    if args.source.lower().endswith((".joblib", ".jbl")):
        try:
            import joblib
        except ImportError:
            print("error: joblib is required to read .joblib files", file=sys.stderr)
            return EXIT_DEPENDENCY
        model = joblib.load(args.source)
    else:
        import pickle
        with open(args.source, "rb") as f:
            model = pickle.load(f)  # noqa: S301 - explicit --trust-pickle opt-in
    X = _load_array(args.example_input) if args.example_input else None
    key = open(args.sign_key, "rb").read() if args.sign_key else None
    info = mle.export(model, args.output, example_inputs=X, optimization_level=args.optimize, compress=args.compress,
                      signing_key=key)
    _emit(info, args.json)
    return EXIT_OK


def cmd_migrate(args) -> int:
    from mle_runtime.migrate import PICKLE_WARNING, describe_legacy, migrate
    if not args.trust_pickle:
        desc = describe_legacy(args.source)
        desc["hint"] = f"{PICKLE_WARNING} Re-run with --trust-pickle to convert it." if desc["migratable"] else \
            "this layout cannot be migrated; re-export the original model"
        _emit(desc, args.json)
        return EXIT_USAGE if desc["migratable"] else EXIT_UNSUPPORTED
    X = _load_array(args.example_input) if args.example_input else None
    _emit(migrate(args.source, args.output, trust_pickle=True, example_inputs=X), args.json)
    return EXIT_OK


def cmd_graph(args) -> int:
    from mle_runtime.format import read_model
    art = read_model(args.model, load_tensors=False)
    try:
        if args.format == "dot":
            print(art.graph.to_dot())
        else:
            _emit(art.graph.summary(), args.json or args.format == "json")
    finally:
        art.close()
    return EXIT_OK


def cmd_optimize(args) -> int:
    import mle_runtime as mle
    _emit(mle.optimize(args.model, args.output, level=args.level), args.json)
    return EXIT_OK


def cmd_keygen(args) -> int:
    from mle_runtime.security.signing import generate_keypair
    priv, pub = generate_keypair()
    for path, data in ((args.private, priv), (args.public, pub)):
        if os.path.exists(path) and not args.force:
            print(f"error: {path} exists (use --force)", file=sys.stderr)
            return EXIT_USAGE
    fd = os.open(args.private, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(priv)
    with open(args.public, "w", encoding="ascii") as f:
        f.write(pub.hex() + "\n")
    _emit({"private_key": args.private, "public_key": args.public, "public_key_hex": pub.hex()}, args.json)
    return EXIT_OK


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    from mle_runtime._version import __version__
    p = argparse.ArgumentParser(prog="mle", description="MLE Runtime: native ML inference")
    p.add_argument("--version", action="version", version=f"mle-runtime {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        sp.set_defaults(func=fn)
        return sp

    def data_args(sp):
        sp.add_argument("--input", help="input array (.npy, .npz or .csv); random if omitted")
        sp.add_argument("--batch-size", type=int, default=32)
        sp.add_argument("--seed", type=int, default=0)

    add("info", cmd_info, "system and build information")
    add("doctor", cmd_doctor, "check the installation")
    add("providers", cmd_providers, "list execution providers")
    add("frameworks", cmd_frameworks, "list framework adapters and their status")
    sp = add("inspect", cmd_inspect, "describe an .mle file without running it")
    sp.add_argument("model")
    sp.add_argument("--metadata", action="store_true", help="include full metadata in text output")
    sp = add("validate", cmd_validate, "verify structure, integrity, graph and (optionally) signature")
    sp.add_argument("model")
    sp.add_argument("--public-key", help="trusted Ed25519 public key (raw 32 bytes or hex)")
    sp = add("run", cmd_run, "run a model")
    sp.add_argument("model")
    data_args(sp)
    sp.add_argument("--method", choices=["predict", "predict_proba", "predict_log_proba", "decision_function",
                                         "transform"])
    sp.add_argument("--provider", default="auto")
    sp.add_argument("--threads", type=int, default=0)
    sp.add_argument("--output", help="save results (.npy / .npz)")
    sp = add("benchmark", cmd_benchmark, "measure latency and throughput")
    sp.add_argument("model")
    data_args(sp)
    sp.add_argument("--method")
    sp.add_argument("--provider", default="auto")
    sp.add_argument("--threads", type=int, default=0)
    sp.add_argument("--runs", type=int, default=100)
    sp.add_argument("--warmup", type=int, default=10)
    sp.add_argument("--scalar", action="store_true", help="disable SIMD kernels")
    sp = add("compare", cmd_compare, "compare native provider against the reference interpreter")
    sp.add_argument("model")
    data_args(sp)
    sp.add_argument("--rtol", type=float, default=1e-6)
    sp.add_argument("--atol", type=float, default=1e-9)
    sp = add("convert", cmd_convert, "convert an ONNX file to .mle")
    sp.add_argument("source")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--optimize", type=int, default=1, choices=[0, 1, 2, 3])
    sp.add_argument("--compress", action="store_true")
    sp.add_argument("--sign-key", help="Ed25519 private key file (raw 32 bytes)")
    sp = add("export", cmd_export, "export a pickled/joblib model file (requires --trust-pickle)")
    sp.add_argument("source")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--trust-pickle", action="store_true", help="I trust this file; unpickling executes code")
    sp.add_argument("--example-input", help="inputs used to validate the export against the original model")
    sp.add_argument("--optimize", type=int, default=1, choices=[0, 1, 2, 3])
    sp.add_argument("--compress", action="store_true")
    sp.add_argument("--sign-key")
    sp = add("migrate", cmd_migrate, "convert an MLE 2.x file to 3.0")
    sp.add_argument("source")
    sp.add_argument("-o", "--output")
    sp.add_argument("--trust-pickle", action="store_true", help="I trust this file; unpickling executes code")
    sp.add_argument("--example-input")
    sp = add("graph", cmd_graph, "print the computation graph")
    sp.add_argument("model")
    sp.add_argument("--format", choices=["summary", "json", "dot"], default="summary")
    sp = add("optimize", cmd_optimize, "rewrite a model with graph optimizations")
    sp.add_argument("model")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--level", type=int, default=2, choices=[0, 1, 2, 3])
    sp = add("keygen", cmd_keygen, "generate an Ed25519 signing key pair")
    sp.add_argument("--private", required=True)
    sp.add_argument("--public", required=True)
    sp.add_argument("--force", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    from mle_runtime.errors import (IntegrityError, MissingDependencyError, MLEError, SignatureError,
                                    UnsupportedFormatVersionError, UnsupportedModelError, LegacyFormatError)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "migrate" and args.trust_pickle and not args.output:
        parser.error("migrate --trust-pickle requires -o/--output")
    try:
        return args.func(args)
    except (IntegrityError, SignatureError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INTEGRITY
    except (UnsupportedModelError, UnsupportedFormatVersionError, LegacyFormatError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNSUPPORTED
    except MissingDependencyError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_DEPENDENCY
    except (MLEError, ValueError, FileNotFoundError, OSError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_FAIL


def _legacy(cmd: str) -> int:
    print(f"note: `mle-{cmd}` is deprecated; use `mle {cmd}`", file=sys.stderr)
    return main([cmd] + sys.argv[1:])


def legacy_export() -> int:
    return _legacy("export")


def legacy_inspect() -> int:
    return _legacy("inspect")


def legacy_benchmark() -> int:
    return _legacy("benchmark")


if __name__ == "__main__":
    sys.exit(main())
