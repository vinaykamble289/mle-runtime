# Benchmarks

`run_benchmarks.py` compares MLE Runtime with each model's own framework and with
pickle/joblib on the same machine: artifact size, cold load (fresh process), warm load,
batch-1 latency, batch-1000 throughput, and output agreement.

```bash
python benchmarks/run_benchmarks.py           # full run (about 20 minutes)
python benchmarks/run_benchmarks.py --quick   # smaller data, fewer repetitions
```

Each run writes `results/benchmark-<timestamp>.json` (raw numbers plus the full hardware and
software environment) and a Markdown summary next to it. Commit both when quoting numbers in
documentation. Results from one machine are indicative only; compare on your own hardware.

## Methodology notes

* Latency is the p50/p95/p99 of `predict_proba` over many runs after a warm-up.
* Cold load runs `python -c "import <lib>; load(...)"` in a new process and reports the median
  of several runs. It includes importing the library; the startup cost of Python + NumPy alone
  is reported separately.
* Every model goes through `mle.export(..., example_inputs=...)`, so a run fails if
  the artifact does not reproduce the framework's outputs.
* Nothing is tuned per model. MLE uses its default thread count; frameworks use their
  defaults, except `n_jobs=-1` for RandomForest and XGBoost.
