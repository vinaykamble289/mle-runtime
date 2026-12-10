"""Write features.json: the machine-readable feature/status manifest.

Statuses follow the release audit vocabulary:
  verified               implemented and covered by automated tests listed in `evidence`
  partially_implemented  works for a documented subset; limits listed in `notes`
  experimental           implemented, not yet covered well enough to rely on
  unverified             implemented/configured but never exercised in this release's testing
  unsupported            deliberately not provided; raises a clear error
  planned                not implemented

The operator, adapter and scikit-learn type lists are derived from the code;
tests/test_docs.py fails if this file is stale.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

V = "verified"
PART = "partially_implemented"
UNV = "unverified"
UNSUP = "unsupported"
PLAN = "planned"

FEATURES = [
    # ---------------------------------------------------------------- format & security
    ("format.v3.read_write", "MLE v3 container: writer, Python reader", V,
     ["tests/unit/test_format.py"], "deterministic output; atomic writes"),
    ("format.v3.native_loader", "Native (C++) bounds-checked loader, mmap on Windows/POSIX", V,
     ["cpp_core/tests/test_native.cpp", "tests/security/test_hostile_inputs.py"],
     "verified on Windows/MSVC; the POSIX mmap path compiles in CI only"),
    ("format.v3.memory_mapped_tensors", "Zero-copy memory-mapped initializers", V,
     ["tests/test_api.py::test_uncompressed_models_are_memory_mapped"], "uncompressed files only"),
    ("format.v3.compression", "zlib section compression with decompression-bomb limits", V,
     ["tests/unit/test_format.py::test_decompression_bomb_rejected", "tests/test_api.py"], None),
    ("format.v3.integrity", "SHA-256 section manifest; header/table/section CRC-32 chain", V,
     ["tests/unit/test_format.py::test_every_single_byte_corruption_is_detected",
      "tests/unit/test_format.py::test_protection_sections_cannot_be_hidden_by_table_damage"], None),
    ("security.signing.ed25519", "Ed25519 signing/verification via the cryptography package", V,
     ["tests/unit/test_format.py::test_signature_valid_and_tamper_detected",
      "tests/test_api.py::test_signed_export_and_verified_load"], "requires the [security] extra"),
    ("security.no_pickle", "Native artifacts contain no pickle; legacy pickle files are never loaded implicitly", V,
     ["tests/test_api.py::test_legacy_files_are_never_unpickled_implicitly"], None),
    ("security.fuzzing.smoke", "Fuzz smoke tests (Hypothesis + native harness, 20k iterations)", V,
     ["tests/security/test_hostile_inputs.py", "cpp_core/tests/fuzz_model_loader.cpp"], None),
    ("security.fuzzing.continuous", "Long-running libFuzzer campaign with sanitizers", UNV,
     [], "CI job is configured; no campaign has been run"),
    ("security.plugins", "Custom native operator plugins", PLAN, [], "would require explicit opt-in"),
    # ---------------------------------------------------------------- runtime
    ("runtime.cpu.native", "Native CPU provider (C++17)", V,
     ["tests/unit/test_operators.py", "tests/parity"], None),
    ("runtime.cpu.avx2_fma", "Runtime-dispatched AVX2+FMA kernels (dot products)", V,
     ["cpp_core/tests/test_native.cpp"], "x86-64 with AVX2 only; other CPUs use scalar kernels"),
    ("runtime.cpu.neon", "ARM NEON kernels", PLAN, [], "ARM builds use scalar kernels (unverified)"),
    ("runtime.threading", "Deterministic thread pool; concurrent runs on one session", V,
     ["cpp_core/tests/test_native.cpp", "tests/test_api.py::test_concurrent_runs_on_one_session",
      "tests/parity/test_sklearn.py::test_input_variants"], None),
    ("runtime.memory_limit", "Per-run intermediate memory limit", V,
     ["tests/test_api.py::test_memory_limit_is_enforced"], None),
    ("runtime.reference_provider", "NumPy reference interpreter (explicit provider)", V,
     ["tests/unit/test_operators.py", "tests/parity"], "specification oracle; slow"),
    ("runtime.fallback", "Fallback to reference only with allow_fallback=True, always warned", V,
     ["tests/test_api.py::test_fallback_requires_opt_in_and_warns"], None),
    ("runtime.gpu.cuda", "CUDA provider", PLAN, [], "no GPU code ships in 3.0.0a1"),
    ("runtime.gpu.other", "ROCm / Metal / Vulkan / DirectML / OpenVINO providers", PLAN, [], None),
    ("runtime.quantization.int8", "INT8 quantized kernels", PLAN, [], None),
    ("runtime.llm", "LLM / transformer inference (KV cache, tokenizers)", PLAN, [], None),
    ("optimization.O1", "Dead-node, identity and redundant-cast elimination", V,
     ["tests/test_api.py::test_optimization_levels_preserve_outputs"], None),
    ("optimization.O2", "O1 + CSE + constant folding", V,
     ["tests/test_api.py::test_optimization_levels_preserve_outputs"], None),
    ("optimization.O3", "Kernel fusion / layout optimization", PART, [], "O3 is currently identical to O2"),
    # ---------------------------------------------------------------- adapters
    ("adapter.sklearn", "scikit-learn estimators, transformers and pipelines", V,
     ["tests/parity/test_sklearn.py"], "see sklearn_types; categorical HGB, SVC, KNN, string OneHot unsupported"),
    ("adapter.xgboost", "XGBoost gbtree (classifier/regressor/Booster)", V,
     ["tests/parity/test_boosting.py"], "categorical splits, vector leaves, dart/gblinear unsupported"),
    ("adapter.lightgbm", "LightGBM (classifier/regressor/Booster)", V,
     ["tests/parity/test_boosting.py"], "categorical splits and linear trees unsupported"),
    ("adapter.catboost", "CatBoost", UNSUP, ["tests/parity/test_boosting.py::test_catboost_is_explicitly_unsupported"],
     "planned"),
    ("adapter.onnx", "ONNX import (default domain operator subset, opset 7+)", PART,
     ["tests/parity/test_onnx.py"], "no Conv/RNN/control flow/ai.onnx.ml; see COMPATIBILITY_MATRIX.md"),
    ("adapter.pytorch", "Direct PyTorch conversion", UNSUP, ["tests/test_api.py::test_fake_2x_exporters_now_raise"],
     "export to ONNX first"),
    ("adapter.tensorflow", "Direct TensorFlow/Keras conversion", UNSUP,
     ["tests/test_api.py::test_fake_2x_exporters_now_raise"], "export to ONNX first"),
    # ---------------------------------------------------------------- interfaces
    ("api.python", "Python API (export/load/inspect/validate/convert/benchmark/...)", V, ["tests/test_api.py"], None),
    ("api.python.legacy_2x", "2.x compatibility names (export_model, load_model, MLERuntime, ...)", V,
     ["tests/test_api.py::test_legacy_api_works"], None),
    ("api.cli", "`mle` command-line interface", V, ["tests/test_cli.py"], None),
    ("api.c_abi", "Stable C ABI (version 1)", V, ["cpp_core/tests/test_c_api.c"], None),
    ("bindings.other_languages", "C#, Java, JavaScript, Rust, Go bindings", PLAN, [], "C ABI is the intended base"),
    ("migration.2x_pickle", "Migration of trusted 2.x pickle-layout files", V,
     ["tests/test_api.py::test_trusted_migration_produces_native_artifact"], "requires --trust-pickle"),
    ("migration.2x_native_layout", "Migration of 2.x native (C++) layout files", UNSUP, [], "re-export the model"),
    # ---------------------------------------------------------------- platforms
    ("platform.windows.x86_64", "Windows x86-64 build + tests (MSVC 2022, CPython 3.11 and 3.15)", V,
     ["tests", "cpp_core/tests"], "verified locally; 3.11 from a clean venv with the installed wheel"),
    ("platform.linux.x86_64", "Linux x86-64 build + tests (GCC 15, CPython 3.14, installed wheel; ASan/UBSan native tests)", V,
     ["tests", "cpp_core/tests"], "verified locally on Ubuntu (WSL2); manylinux wheels are built and tested by the release workflow"),
    ("platform.linux.aarch64", "Linux aarch64 wheels", UNV, [], "cibuildwheel configured; tested by CI at release time"),
    ("platform.macos", "macOS builds (x86-64 / arm64)", UNV, [], "cibuildwheel configured, not yet run"),
    ("platform.python_versions", "CPython 3.10, 3.12, 3.13 wheels", UNV, [], "CPython 3.11, 3.14 and 3.15 were built and tested locally; the others only in CI"),
]


def build():
    import mle_runtime as mle
    from mle_runtime.exporters.base import adapters
    from mle_runtime.exporters.sklearn_exporter import supported_types
    from mle_runtime.ops.registry import all_schemas
    return {
        "schema": 1,
        "version": mle.__version__,
        "features": [{"id": i, "description": d, "status": s, "evidence": e, "notes": n}
                     for i, d, s, e, n in FEATURES],
        "operators": sorted(all_schemas()),
        "adapters": sorted(adapters()),
        "sklearn_types": sorted(supported_types()),
    }


if __name__ == "__main__":
    with open(os.path.join(ROOT, "features.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(build(), f, indent=2)
        f.write("\n")
