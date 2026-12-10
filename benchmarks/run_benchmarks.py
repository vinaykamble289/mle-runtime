"""Reproducible benchmarks: MLE Runtime vs. the original framework and pickle/joblib.

    python benchmarks/run_benchmarks.py [--quick] [--out benchmarks/results]

Requires mle-runtime to be importable (installed wheel, or PYTHONPATH=<repo> after
scripts/dev_build.py); child processes for cold-load timing inherit the environment.

For every model it measures, on the same machine and inputs:
  * artifact size: pickle (protocol 5), joblib, .mle, .mle (zlib)
  * cold load: a fresh Python process that imports the library and loads the
    model (median of N processes; includes interpreter + import time, which is
    reported separately so it can be subtracted)
  * warm load: load in the current process (OS page cache warm)
  * latency at batch 1 and throughput at batch 1000: framework predict vs. MLE
    native provider (p50/p95/p99 over many runs)
  * output agreement between the two

Results are written as JSON (raw) and Markdown (summary) together with the
hardware/software environment. Nothing here is tuned per model.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def environment():
    import mle_runtime as mle
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "cpu_count": os.cpu_count(), "mle_runtime": mle.__version__,
           "numpy": np.__version__, "mle_system": mle.get_system_info()}
    for mod in ("sklearn", "xgboost", "lightgbm", "joblib"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    return env


def timeit(fn, runs, warmup=5):
    for _ in range(warmup):
        fn()
    t = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        t[i] = time.perf_counter() - t0
    t *= 1e3
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "mean_ms": float(t.mean()), "runs": runs}


def cold_load(code: str, reps: int) -> float:
    times = []
    for _ in range(reps):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        times.append(float(out.stdout.strip().splitlines()[-1]))
    return statistics.median(times)


def models(quick: bool):
    from sklearn.datasets import make_classification
    from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n_train = 5000 if quick else 20000
    X, y = make_classification(n_samples=n_train, n_features=32, n_informative=16, n_classes=3, random_state=0)
    specs = [
        ("logreg_pipeline", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("random_forest_100", lambda: RandomForestClassifier(n_estimators=100, max_depth=12, random_state=0,
                                                              n_jobs=-1)),
        ("gradient_boosting_100", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                                      random_state=0)),
        ("hist_gradient_boosting_100", lambda: HistGradientBoostingClassifier(max_iter=100, random_state=0)),
    ]
    try:
        import xgboost as xgb
        specs.append(("xgboost_200", lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, n_jobs=os.cpu_count())))
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        specs.append(("lightgbm_200", lambda: lgb.LGBMClassifier(n_estimators=200, num_leaves=31, verbose=-1)))
    except ImportError:
        pass
    for name, make in specs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield name, make().fit(X, y), X


def bench_model(name, model, X, workdir: Path, quick: bool):
    import joblib
    import mle_runtime as mle
    runs1 = 200 if quick else 1000
    runs_big = 20 if quick else 100
    reps = 3 if quick else 7
    res = {"model": name, "type": type(model).__name__}
    pkl, jbl = workdir / f"{name}.pkl", workdir / f"{name}.joblib"
    mlep, mlez = workdir / f"{name}.mle", workdir / f"{name}.z.mle"
    with open(pkl, "wb") as f:
        pickle.dump(model, f, protocol=5)
    joblib.dump(model, jbl)
    info = mle.export(model, str(mlep), example_inputs=X[:256])
    mle.export(model, str(mlez), compress=True)
    res["export_validation_passed"] = info["validation"]["passed"]
    res["size_bytes"] = {"pickle": pkl.stat().st_size, "joblib": jbl.stat().st_size, "mle": mlep.stat().st_size,
                         "mle_zlib": mlez.stat().st_size}

    # Cold load in a fresh interpreter: time measured inside the child, around import+load only.
    pre = "import time; t0=time.perf_counter(); "
    res["cold_load_ms"] = {
        "python_startup_import_numpy": cold_load("import time; t0=time.perf_counter(); import numpy; "
                                                 "print((time.perf_counter()-t0)*1e3)", reps),
        "pickle": cold_load(pre + f"import pickle; m=pickle.load(open(r'{pkl}','rb')); "
                            "print((time.perf_counter()-t0)*1e3)", reps),
        "joblib": cold_load(pre + f"import joblib; m=joblib.load(r'{jbl}'); print((time.perf_counter()-t0)*1e3)", reps),
        "mle": cold_load(pre + f"import mle_runtime as mle; s=mle.load(r'{mlep}'); "
                         "print((time.perf_counter()-t0)*1e3)", reps),
    }
    res["warm_load_ms"] = {
        "pickle": timeit(lambda: pickle.load(open(pkl, "rb")), 20, 2)["p50_ms"],
        "joblib": timeit(lambda: joblib.load(jbl), 20, 2)["p50_ms"],
        "mle": timeit(lambda: mle.load(str(mlep)).close(), 50, 3)["p50_ms"],
    }
    sess = mle.load(str(mlep))
    x1 = X[:1].copy()
    xb = np.ascontiguousarray(X[:1000])
    method = "predict_proba"
    ref_b = getattr(model, method)(xb)
    got_b = getattr(sess, method)(xb)
    res["max_abs_diff_predict_proba"] = float(np.max(np.abs(np.asarray(ref_b, np.float64) - got_b)))
    res["label_agreement"] = float(np.mean(model.predict(xb) == sess.predict(xb)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res["latency_batch1"] = {"framework": timeit(lambda: getattr(model, method)(x1), runs1),
                                 "mle": timeit(lambda: getattr(sess, method)(x1), runs1)}
        res["batch1000"] = {"framework": timeit(lambda: getattr(model, method)(xb), runs_big),
                            "mle": timeit(lambda: getattr(sess, method)(xb), runs_big)}
    for k in ("framework", "mle"):
        res["batch1000"][k]["rows_per_s"] = 1000 / (res["batch1000"][k]["p50_ms"] / 1e3)
    res["mle_threads"] = sess.benchmark(xb, runs=1, warmup=0).threads
    res["mle_kernel_isa"] = sess.kernel_isa
    sess.close()
    return res


def markdown(env, results) -> str:
    lines = ["# MLE Runtime benchmark results", "",
             f"- mle-runtime {env['mle_runtime']}, Python {env['python']}, NumPy {env['numpy']}, "
             f"scikit-learn {env['sklearn']}, XGBoost {env['xgboost']}, LightGBM {env['lightgbm']}",
             f"- {env['platform']}, {env['processor'] or env['machine']}, {env['cpu_count']} logical CPUs, "
             f"MLE kernels: {results[0]['mle_kernel_isa'] if results else '?'}", "",
             "Latency columns are p50 of `predict_proba` (milliseconds). Cold load is measured in a fresh "
             "process and includes importing the library; Python start-up + NumPy import alone is listed "
             "for reference. Numbers are from one machine and are indicative only.", "",
             "| model | pickle size | .mle size | cold load pickle / joblib / mle (ms) | batch-1 framework / mle (ms) "
             "| batch-1000 framework / mle (ms) | max abs diff | label agreement |",
             "|---|---:|---:|---|---|---|---:|---:|"]
    for r in results:
        s, c, l1, lb = r["size_bytes"], r["cold_load_ms"], r["latency_batch1"], r["batch1000"]
        lines.append(f"| {r['model']} | {s['pickle']:,} | {s['mle']:,} | {c['pickle']:.1f} / {c['joblib']:.1f} / "
                     f"{c['mle']:.1f} | {l1['framework']['p50_ms']:.3f} / {l1['mle']['p50_ms']:.3f} | "
                     f"{lb['framework']['p50_ms']:.2f} / {lb['mle']['p50_ms']:.2f} | "
                     f"{r['max_abs_diff_predict_proba']:.1e} | {r['label_agreement']:.4f} |")
    if results:
        lines += ["", f"Python start-up + `import numpy` (fresh process): "
                      f"{results[0]['cold_load_ms']['python_startup_import_numpy']:.1f} ms."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    results = []
    with tempfile.TemporaryDirectory() as td:
        for name, model, X in models(a.quick):
            print(f"benchmarking {name} ...", flush=True)
            results.append(bench_model(name, model, X, Path(td), a.quick))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"benchmark-{stamp}.json").write_text(json.dumps({"environment": env, "results": results}, indent=2))
    md = markdown(env, results)
    (out / f"benchmark-{stamp}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
