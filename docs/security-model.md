# Security model

## Threat model

An `.mle` file may come from an untrusted source: a model registry, a download, a shared
drive. The attacker controls every byte of it. MLE Runtime must then:

1. never execute code from the file;
2. not crash, read or write out of bounds, or loop forever while loading or running it;
3. bound the memory and CPU it causes to be used (configurable limits);
4. detect accidental corruption;
5. when the caller supplies a trusted public key, accept the file only if it was signed by
   the matching private key and not modified since.

Non-goals: confidentiality of model weights (no encryption in 3.0), and protection against a
compromised host process.

## Mechanisms

| goal | mechanism | where |
|---|---|---|
| no code execution | the format has no code-bearing construct. Metadata is JSON, graphs reference a fixed operator set, there are no plugins. Legacy pickle files are refused unless `trust_pickle=True` | `format/`, `session.py`, `migrate.py` |
| memory safety | every offset/length/count is checked before use, with overflow-checked arithmetic; strings, ranks, nodes, tensors and sections are bounded; the graph is validated before planning (definitions, acyclicity, arity, attribute types, tree child ordering) | `cpp_core/src/model.cpp`, `session.cpp`, `kernels.cpp` |
| no hidden bytes | padding must be zero, no trailing bytes, reserved fields zero | both readers |
| corruption detection | header CRC → section-table CRC → per-section CRC-32 (always checked natively) + optional SHA-256 manifest; the header declares which protection sections exist | format spec |
| tamper detection | Ed25519 over a domain-separated SHA-256 manifest. Verification uses the caller's key; the embedded key is informational | `security/signing.py` |
| decompression bombs | inflated size must equal the declared size, capped by `max_decompressed` | `format/reader.py` |
| runtime memory | optional per-run limit on live intermediate tensors (`memory_limit_bytes`) | `MemoryAccountant` |

Cryptography comes from the `cryptography` package (OpenSSL). MLE Runtime contains no
cryptographic primitive except CRC-32, which is used only to detect corruption, not as
security.

## What a signature does and does not mean

A valid signature means the file was produced by someone holding the private key, and has
not been modified since. It says nothing about whether the model is accurate or benign. An
unsigned file loads normally unless you pass `public_key=` (or `require_signature=True` to
the reader).

## Testing

* `tests/unit/test_format.py`: corruption at every byte offset, truncation, trailing data,
  version/feature patches, limits, decompression bomb, signature substitution and tampering.
* `tests/security/test_hostile_inputs.py`: Hypothesis-generated random files and structured
  mutations, fed to both the Python reader and the native loader in-process.
* `cpp_core/tests/fuzz_model_loader.cpp`: libFuzzer entry point. CTest runs it in standalone
  mode for 20,000 iterations. Build with `-DMLE_SANITIZE=address,undefined` to run it under
  sanitizers.

Not yet done: a long-running fuzzing campaign and an external security review. The 3.0
pre-releases should be treated accordingly.

## Legacy (2.x) files

MLE 2.x Python exports are a JSON header followed by `pickle.dumps(model)`. Unpickling runs
whatever code the file's author chose. 3.0:

* identifies these files by their magic number and refuses to load them (`LegacyFormatError`);
* can describe them without unpickling (`mle migrate FILE` without `--trust-pickle`);
* unpickles only on explicit request (`--trust-pickle` / `trust_pickle=True`), with a warning,
  and only to convert the model into a native `.mle` file that contains no pickle.
