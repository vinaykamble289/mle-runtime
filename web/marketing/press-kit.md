# MLE Runtime: messaging and press kit

## One-liner

Pickle-free, native inference for classical ML: export once, verify parity, serve anywhere.

## Taglines

- Ship the model, not the training stack.
- Your model, minus the pickle.
- Parity-checked. Signed. Native.

## Elevator pitch (50 words)

MLE Runtime turns trained scikit-learn, XGBoost and LightGBM models into a single `.mle` file and runs it
with a small, hardened C++ engine. There is no pickle and no training framework in production. Every export
is checked against the original model. Files can be signed. On our benchmarks, single-row latency is 5–98× lower.

## Boilerplate (100 words)

MLE Runtime is an open-source (MIT) inference runtime for classical machine-learning models. It converts
scikit-learn pipelines, XGBoost and LightGBM models, and a subset of ONNX graphs into a compact, memory-mappable
`.mle` file containing only a computation graph, tensors and metadata. A native C++ engine executes the file
with only NumPy installed. Every export can be checked for parity against the original model, files can carry
Ed25519 signatures, and the loader is designed and tested to handle hostile input. MLE Runtime is
developed by Vinay Kamble. Version 3.0 is currently in alpha.

## Audiences and what they care about

| audience | message |
|---|---|
| ML engineers / MLOps | smaller images, faster cold starts, one file to deploy, a CLI to inspect and benchmark |
| Platform & security teams | no code execution on load, signed artifacts, a fuzz-tested loader, a documented threat model |
| Data scientists | `mle.export(model, path, example_inputs=X)`, one line that verifies itself |
| Backend engineers | thread-safe sessions, a C ABI, predictable latency |

## Key facts (keep these accurate)

| fact | value | source |
|---|---|---|
| current version | 3.0.0a1 (alpha) | `mle_runtime/_version.py` |
| license | MIT | `LICENSE` |
| scikit-learn types | 76, all parity-tested | `features.json`, `tests/parity/test_sklearn.py` |
| operators | 62 (opset `mle:1`) | `docs/specifications/operators.md` |
| single-row latency vs framework | 5–98× lower (6 models, one machine) | `benchmarks/results/benchmark-20261211-002428.md` |
| cold start | ~0.22–0.33 s vs ~2.8–4.1 s (pickle/joblib) | same |
| known slower case | XGBoost, batch 1,000: 34.4 ms vs 14.9 ms | same |
| platforms tested in development | Windows x86-64 (CPython 3.11, 3.15), Linux x86-64 (CPython 3.14) | `PROGRESS.md` |

## Claims to avoid

- "Faster than X" without the batch size, model, and "on our benchmark machine".
- "Production-ready", "secure" or "audited". Say "alpha", "designed and tested for hostile input", and
  "no external review yet".
- "Supports PyTorch/TensorFlow". Say "MLP-style networks via ONNX".
- Any GPU, quantization or LLM support. These are planned, not shipped.

## Visual identity

- Colours: teal `#0f8b8d` (accent), navy `#0c1726` (hero background), ink `#0f1b2d`.
- Logo mark: the lowercase monospace letters `mle` on a teal-to-blue rounded square (see `web/assets/style.css`, `.logo`).
- Type: system UI font for text, monospace for code.
