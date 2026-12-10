# Social posts: MLE Runtime 3.0.0a1

Ready-to-post drafts. Keep the numbers as they are, or re-measure first. Always say "alpha".

---

## X / Twitter, Bluesky, Mastodon (thread)

**1/**
Shipping a scikit-learn model usually means `joblib.load()` in production: the whole training stack,
multi-second cold starts, and a file that can run arbitrary code when it loads.

MLE Runtime 3.0 (alpha) takes a different approach. 🧵

**2/**
`mle.export(model, "model.mle", example_inputs=X)`

The model becomes a graph plus tensors. There is no pickle inside. Export reloads the file and checks
that it reproduces your model's outputs, and refuses to write the file if it doesn't.

**3/**
In production you need only numpy and the C++ engine:

`mle.load("model.mle").predict_proba(X)`

Single-row latency on our test machine:
RandomForest 39.9 → 1.0 ms
HistGradientBoosting 15.4 → 0.16 ms
LightGBM 1.7 → 0.33 ms

**4/**
Cold start dropped from ~3 s to ~0.25 s, because scikit-learn and XGBoost are never imported.

The honest caveat: XGBoost at batch 1,000 is still 2.3× slower than XGBoost itself. That's next on the roadmap.

**5/**
Supported: 76 scikit-learn types (pipelines included), XGBoost, LightGBM, and a subset of ONNX.
You also get Ed25519-signed artifacts, a CLI and a C ABI. MIT licensed.

`pip install --pre mle-runtime`
https://vinaykamble289.github.io/mle-runtime/

---

## LinkedIn

I've just released an alpha of **MLE Runtime 3.0**, an open-source inference engine for classical ML models.

The problem: most scikit-learn, XGBoost and LightGBM models reach production as pickle files. That means
installing the training stack at inference time, waiting seconds for cold starts, and loading files that
can execute arbitrary code.

MLE Runtime exports a model to a single `.mle` file (a graph, tensors and metadata, with no pickle) and runs
it with a small C++ engine:

✅ Parity checked at export: the file is written only if it reproduces your model's outputs
✅ 76 scikit-learn types including Pipelines and ColumnTransformers, plus XGBoost, LightGBM and part of ONNX
✅ Optional Ed25519 signatures, and a loader built to handle hostile files
✅ On our benchmark machine: 5–98× lower single-row latency, and ~0.25 s cold starts instead of ~3 s

It's an alpha, and the docs say plainly where it's slower (large XGBoost batches) and what isn't supported yet.
I'd love feedback from anyone serving classical ML models in production.

📦 pip install --pre mle-runtime
📖 https://vinaykamble289.github.io/mle-runtime/
💻 https://github.com/vinaykamble289/mle-runtime

#MachineLearning #MLOps #Python #OpenSource #scikitlearn

---

## Hacker News (Show HN)

**Title:** Show HN: MLE Runtime – pickle-free native inference for scikit-learn/XGBoost/LightGBM

**Text:**
MLE Runtime converts trained classical ML models into a single file (graph, tensors and JSON, no pickle)
and runs it with a small C++ engine. In production you only need numpy and the engine, not the training
framework.

Things I cared about:
- Export checks parity against the original model, and refuses to write a file that disagrees.
- The loader treats every file as hostile: bounds checks, graph validation, checksums, optional Ed25519
  signatures. The test suite flips every byte of a reference file and expects each change to be caught.
- Unsupported models fail with a specific reason. Nothing is approximated silently.

Benchmarks (one Windows machine, details in the repo): single-row latency is 5–98× lower than the
frameworks' own predict_proba, and cold start is ~0.25 s vs ~3 s for joblib. It is slower than XGBoost at
large batches, which is next on the list.

It's an alpha (3.0.0a1), MIT licensed. Feedback on models that fail to convert is especially welcome.

---

## Reddit (r/MachineLearning [P], r/Python, r/mlops)

**Title:** [P] MLE Runtime 3.0 alpha: run scikit-learn/XGBoost/LightGBM models without pickle or the training framework

Body: use the Hacker News text, then add the benchmark table from `launch-announcement.md`.
