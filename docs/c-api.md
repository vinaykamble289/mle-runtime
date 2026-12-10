# C ABI (version 1)

Header: `cpp_core/include/mle/c_api.h`. Library: `mle_c` (shared). Build it with
`-DMLE_BUILD_C_API=ON`:

```bash
cmake -S cpp_core -B build/native -DMLE_BUILD_C_API=ON -DMLE_BUILD_TESTS=ON
cmake --build build/native --config Release
ctest --test-dir build/native
```

## Rules

* Handles (`mle_model`, `mle_session`, `mle_tensor`) are opaque. Each `*_load`/`*_create`
  that succeeds transfers ownership; release each handle exactly once with its `*_release`.
  Releasing `NULL` is a no-op.
* Functions return `MLE_OK` (0) or an `mle_status`. If `error` is non-NULL, a failure stores
  a heap-allocated UTF-8 message there; free it with `mle_string_free`.
* No C++ exception crosses the boundary.
* Models are immutable. `mle_session_run` may be called concurrently on one session.
* ABI compatibility: a client built against `MLE_C_ABI_VERSION` N may use a library when
  `mle_abi_version() == N`. Within ABI 1, existing functions keep their signatures and
  semantics; new functions may be added.

## Example

```c
#include "mle/c_api.h"
#include <stdio.h>

int main(void) {
    char* err = NULL;
    mle_model* model = NULL;
    mle_session* session = NULL;
    if (mle_abi_version() != MLE_C_ABI_VERSION) return 1;
    if (mle_model_load("model.mle", 1, &model, &err) != MLE_OK) { fprintf(stderr, "%s\n", err); mle_string_free(err); return 1; }
    if (mle_session_create(model, 0, &session, &err) != MLE_OK) { fprintf(stderr, "%s\n", err); mle_string_free(err); return 1; }

    double x[2 * 4] = {5.1, 3.5, 1.4, 0.2, 6.7, 3.0, 5.2, 2.3};
    int64_t shape[2] = {2, 4};
    mle_tensor* in = NULL;
    mle_tensor_create(MLE_FLOAT64, shape, 2, x, sizeof x, &in, NULL);

    const char* in_names[1] = {"X"};
    const char* out_names[1] = {"probabilities"};
    const mle_tensor* ins[1] = {in};
    mle_tensor* out = NULL;
    if (mle_session_run(session, 1, in_names, ins, 1, out_names, &out, &err) == MLE_OK) {
        const double* p = (const double*)mle_tensor_data(out);
        printf("P(class 0 | row 0) = %f\n", p[0]);
        mle_tensor_release(out);
    } else {
        fprintf(stderr, "%s\n", err);
        mle_string_free(err);
    }
    mle_tensor_release(in);
    mle_session_release(session);
    mle_model_release(model);
    return 0;
}
```

Graph input and output names, and the meaning of each output, are in the model metadata
(`mle_model_metadata_json`; see the `methods` key) and in `mle inspect`.

`cpp_core/tests/test_c_api.c` is a complete, tested client.
