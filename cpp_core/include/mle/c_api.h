/* MLE Runtime — stable C ABI (version 1).
 *
 * Conventions
 *   - All handles are opaque. Every *_create / *_load function that returns a
 *     handle transfers ownership to the caller, who must call the matching
 *     *_release function exactly once. Releasing NULL is a no-op.
 *   - Functions return MLE_OK (0) on success or an mle_status code. When
 *     `error` is non-NULL and a call fails, *error receives a heap string that
 *     the caller frees with mle_string_free.
 *   - Strings are UTF-8. Borrowed `const char*` results stay valid for the
 *     lifetime of the handle they were obtained from.
 *   - No C++ exception ever crosses this boundary.
 *   - Thread safety: models are immutable; mle_session_run may be called
 *     concurrently on one session. Tensors must not be shared across threads
 *     while being released.
 */
#ifndef MLE_C_API_H
#define MLE_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(MLE_C_API_BUILD)
#define MLE_API __declspec(dllexport)
#elif defined(MLE_C_API_STATIC)
#define MLE_API
#else
#define MLE_API __declspec(dllimport)
#endif
#else
#define MLE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MLE_C_ABI_VERSION 1u

typedef enum mle_status {
    MLE_OK = 0,
    MLE_ERR_FORMAT = 1,
    MLE_ERR_INTEGRITY = 2,
    MLE_ERR_UNSUPPORTED_VERSION = 3,
    MLE_ERR_GRAPH = 4,
    MLE_ERR_UNSUPPORTED_OPERATOR = 5,
    MLE_ERR_INFERENCE = 6,
    MLE_ERR_RESOURCE_LIMIT = 7,
    MLE_ERR_IO = 8,
    MLE_ERR_INVALID_ARGUMENT = 9,
    MLE_ERR_INTERNAL = 10
} mle_status;

typedef enum mle_dtype {
    MLE_FLOAT32 = 1, MLE_FLOAT64 = 2, MLE_FLOAT16 = 3, MLE_BFLOAT16 = 4, MLE_INT8 = 5,
    MLE_UINT8 = 6, MLE_INT16 = 7, MLE_INT32 = 8, MLE_INT64 = 9, MLE_BOOL = 10
} mle_dtype;

typedef struct mle_model mle_model;
typedef struct mle_session mle_session;
typedef struct mle_tensor mle_tensor;

/* Version negotiation: a client built against ABI N may use the library if
 * mle_abi_version() == N. */
MLE_API uint32_t mle_abi_version(void);
MLE_API const char* mle_version_string(void);
MLE_API void mle_string_free(char* s);

/* Models */
MLE_API mle_status mle_model_load(const char* utf8_path, int verify_checksums, mle_model** out, char** error);
MLE_API mle_status mle_model_load_buffer(const void* data, size_t size, int verify_checksums, mle_model** out, char** error);
MLE_API void mle_model_release(mle_model* model);
MLE_API size_t mle_model_input_count(const mle_model* model);
MLE_API size_t mle_model_output_count(const mle_model* model);
MLE_API const char* mle_model_input_name(const mle_model* model, size_t index);
MLE_API const char* mle_model_output_name(const mle_model* model, size_t index);
MLE_API int mle_model_input_dtype(const mle_model* model, size_t index);
/* Metadata JSON (not NUL-terminated inside the file; this returns a NUL-terminated copy owned by the model). */
MLE_API const char* mle_model_metadata_json(const mle_model* model);

/* Sessions. num_threads <= 0 selects the default. */
MLE_API mle_status mle_session_create(const mle_model* model, int num_threads, mle_session** out, char** error);
MLE_API void mle_session_release(mle_session* session);

/* Tensors. mle_tensor_create copies `nbytes` from `data` (which must equal
 * numel * dtype size). */
MLE_API mle_status mle_tensor_create(mle_dtype dtype, const int64_t* shape, size_t rank, const void* data,
                                     size_t nbytes, mle_tensor** out, char** error);
MLE_API void mle_tensor_release(mle_tensor* tensor);
MLE_API mle_dtype mle_tensor_dtype(const mle_tensor* tensor);
MLE_API size_t mle_tensor_rank(const mle_tensor* tensor);
MLE_API const int64_t* mle_tensor_shape(const mle_tensor* tensor);
MLE_API const void* mle_tensor_data(const mle_tensor* tensor);
MLE_API size_t mle_tensor_nbytes(const mle_tensor* tensor);

/* Run inference. `outputs` must have room for n_outputs handles; on success each
 * receives a new tensor owned by the caller. output_names may be NULL when
 * n_outputs equals the model's output count (all outputs in declaration order). */
MLE_API mle_status mle_session_run(mle_session* session, size_t n_inputs, const char* const* input_names,
                                   const mle_tensor* const* inputs, size_t n_outputs,
                                   const char* const* output_names, mle_tensor** outputs, char** error);

/* Providers and hardware */
MLE_API size_t mle_provider_count(void);
MLE_API const char* mle_provider_name(size_t index);
MLE_API const char* mle_cpu_features(void); /* static string, e.g. "x86_64 sse2 avx avx2 fma" */

#ifdef __cplusplus
}
#endif
#endif /* MLE_C_API_H */
