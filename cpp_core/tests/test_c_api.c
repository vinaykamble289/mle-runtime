/* C ABI test, compiled as C (not C++). Builds a tiny artifact with the
 * file-format rules from the specification, then loads and runs it. */
#include "mle/c_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)

/* Little-endian writer helpers */
typedef struct { unsigned char* p; size_t n, cap; } buf;
static void put(buf* b, const void* d, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 64; b->p = (unsigned char*)realloc(b->p, b->cap); }
    memcpy(b->p + b->n, d, n); b->n += n;
}
static void u8(buf* b, unsigned v) { unsigned char c = (unsigned char)v; put(b, &c, 1); }
static void u32(buf* b, uint32_t v) { unsigned char c[4]; int i; for (i = 0; i < 4; i++) c[i] = (unsigned char)(v >> (8 * i)); put(b, c, 4); }
static void u64(buf* b, uint64_t v) { unsigned char c[8]; int i; for (i = 0; i < 8; i++) c[i] = (unsigned char)(v >> (8 * i)); put(b, c, 8); }
static void str(buf* b, const char* s) { u32(b, (uint32_t)strlen(s)); put(b, s, strlen(s)); }
static void pad(buf* b, size_t a) { while (b->n % a) u8(b, 0); }

static uint32_t crc32_ieee(const unsigned char* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu; size_t i; int k;
    for (i = 0; i < n; i++) { c ^= p[i]; for (k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; }
    return ~c;
}

int main(void) {
    buf meta = {0}, graph = {0}, idx = {0}, data = {0}, file = {0};
    double W[4] = {2, 0, 0, 3}; /* Y = Relu(X @ W) */
    const unsigned char magic[8] = {0x89, 'M', 'L', 'E', '\r', '\n', 0x1A, '\n'};
    buf* secs[4]; uint32_t kinds[4] = {1, 2, 3, 4}, aligns[4] = {8, 8, 8, 64};
    uint64_t offs[4]; int i;
    mle_model* model = NULL; mle_session* sess = NULL; mle_tensor* in = NULL; mle_tensor* out[1] = {NULL};
    char* err = NULL; mle_status st;
    double x[4] = {1, -1, 0.5, 2};
    int64_t shape[2] = {2, 2};
    const char* in_names[1] = {"X"};
    const mle_tensor* ins[1];
    unsigned char hdr[64];
    uint32_t hc;

    put(&meta, "{}", 2);
    u32(&graph, 1); str(&graph, "mle"); u32(&graph, 1);
    u32(&graph, 1); str(&graph, "X"); u8(&graph, 2); u8(&graph, 2); u64(&graph, (uint64_t)-1); u64(&graph, 2); str(&graph, "N"); str(&graph, "");
    u32(&graph, 1); str(&graph, "Y"); u8(&graph, 2); u8(&graph, 2); u64(&graph, (uint64_t)-1); u64(&graph, 2); str(&graph, ""); str(&graph, "");
    u32(&graph, 2);
    str(&graph, "MatMul"); str(&graph, "mm"); u32(&graph, 2); str(&graph, "X"); str(&graph, "W"); u32(&graph, 1); str(&graph, "Z"); u32(&graph, 0);
    str(&graph, "Relu"); str(&graph, "r"); u32(&graph, 1); str(&graph, "Z"); u32(&graph, 1); str(&graph, "Y"); u32(&graph, 0);
    u32(&idx, 1); str(&idx, "W"); u8(&idx, 2); u8(&idx, 2); u8(&idx, 0); u8(&idx, 0); u64(&idx, 2); u64(&idx, 2); u64(&idx, 0); u64(&idx, 32);
    for (i = 0; i < 4; i++) { uint64_t bits; memcpy(&bits, &W[i], 8); u64(&data, bits); }

    secs[0] = &meta; secs[1] = &graph; secs[2] = &idx; secs[3] = &data;
    for (i = 0; i < 64 + 4 * 48; i++) u8(&file, 0);
    for (i = 0; i < 4; i++) { pad(&file, aligns[i]); offs[i] = file.n; put(&file, secs[i]->p, secs[i]->n); }
    for (i = 0; i < 4; i++) {
        buf e = {0};
        u32(&e, kinds[i]); u32(&e, 0); u64(&e, offs[i]); u64(&e, secs[i]->n); u64(&e, secs[i]->n);
        u32(&e, crc32_ieee(secs[i]->p, secs[i]->n)); u32(&e, aligns[i]); u64(&e, 0);
        memcpy(file.p + 64 + 48 * i, e.p, 48); free(e.p);
    }
    {
        buf h = {0};
        put(&h, magic, 8); u8(&h, 3); u8(&h, 0); u8(&h, 0); u8(&h, 0); u32(&h, 64); u32(&h, 0); u32(&h, 4);
        u64(&h, 64); u64(&h, file.n); u32(&h, 0x01020304u); u32(&h, 0); u32(&h, 0);
        u32(&h, crc32_ieee(file.p + 64, 4 * 48)); u32(&h, 0); u32(&h, 0); /* table CRC, header CRC, reserved */
        memcpy(hdr, h.p, 64); free(h.p);
        hc = crc32_ieee(hdr, 64);
        for (i = 0; i < 4; i++) hdr[56 + i] = (unsigned char)(hc >> (8 * i));
        memcpy(file.p, hdr, 64);
    }

    CHECK(mle_abi_version() == MLE_C_ABI_VERSION);
    printf("mle %s, cpu: %s, providers: %u\n", mle_version_string(), mle_cpu_features(), (unsigned)mle_provider_count());
    st = mle_model_load_buffer(file.p, file.n, 1, &model, &err);
    if (st != MLE_OK) { printf("load failed: %s\n", err ? err : "?"); mle_string_free(err); return 1; }
    CHECK(mle_model_input_count(model) == 1);
    CHECK(strcmp(mle_model_input_name(model, 0), "X") == 0);
    CHECK(strcmp(mle_model_output_name(model, 0), "Y") == 0);
    CHECK(mle_model_input_dtype(model, 0) == MLE_FLOAT64);
    CHECK(strcmp(mle_model_metadata_json(model), "{}") == 0);
    CHECK(mle_session_create(model, 1, &sess, &err) == MLE_OK);
    CHECK(mle_tensor_create(MLE_FLOAT64, shape, 2, x, sizeof x, &in, &err) == MLE_OK);
    ins[0] = in;
    st = mle_session_run(sess, 1, in_names, ins, 1, NULL, out, &err);
    CHECK(st == MLE_OK);
    if (st == MLE_OK) {
        const double* y = (const double*)mle_tensor_data(out[0]);
        CHECK(mle_tensor_rank(out[0]) == 2 && mle_tensor_shape(out[0])[0] == 2);
        CHECK(fabs(y[0] - 2.0) < 1e-15 && y[1] == 0.0 && fabs(y[2] - 1.0) < 1e-15 && fabs(y[3] - 6.0) < 1e-15);
        mle_tensor_release(out[0]);
    }
    /* Error path: wrong nbytes */
    {
        mle_tensor* bad = NULL;
        CHECK(mle_tensor_create(MLE_FLOAT64, shape, 2, x, 3, &bad, &err) == MLE_ERR_INVALID_ARGUMENT);
        CHECK(err != NULL && bad == NULL);
        mle_string_free(err); err = NULL;
    }
    /* Error path: corrupt image */
    {
        mle_model* m2 = NULL;
        file.p[file.n - 1] ^= 0xFF;
        CHECK(mle_model_load_buffer(file.p, file.n, 1, &m2, &err) == MLE_ERR_INTEGRITY);
        mle_string_free(err); err = NULL;
    }
    mle_tensor_release(in);
    mle_session_release(sess);
    mle_model_release(model);
    mle_model_release(NULL);
    free(meta.p); free(graph.p); free(idx.p); free(data.p); free(file.p);
    printf(failures ? "C API test FAILED\n" : "C API test passed\n");
    return failures ? 1 : 0;
}
