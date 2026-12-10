// AVX2 + FMA kernels. This translation unit is compiled with -mavx2 -mfma on
// GCC/Clang (MSVC accepts the intrinsics without /arch). Functions here are only
// called after cpu_features() confirms AVX2 and FMA *and* OS support for YMM
// state, so baseline builds remain safe on pre-AVX2 processors.
#include "internal.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

namespace mle {
namespace {

inline double hsum256d(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v), hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, sh));
}
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

void dot4_f64(const double* a, const double* b0, const double* b1, const double* b2, const double* b3,
              int64_t k, double* out) {
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 4 <= k; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        s0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b0 + i), s0);
        s1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b1 + i), s1);
        s2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b2 + i), s2);
        s3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b3 + i), s3);
    }
    double r0 = hsum256d(s0), r1 = hsum256d(s1), r2 = hsum256d(s2), r3 = hsum256d(s3);
    for (; i < k; ++i) {
        r0 += a[i] * b0[i]; r1 += a[i] * b1[i]; r2 += a[i] * b2[i]; r3 += a[i] * b3[i];
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

void dot4_f32(const float* a, const float* b0, const float* b1, const float* b2, const float* b3,
              int64_t k, float* out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + i), s0);
        s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + i), s1);
        s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + i), s2);
        s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + i), s3);
    }
    float r0 = hsum256(s0), r1 = hsum256(s1), r2 = hsum256(s2), r3 = hsum256(s3);
    for (; i < k; ++i) {
        r0 += a[i] * b0[i]; r1 += a[i] * b1[i]; r2 += a[i] * b2[i]; r3 += a[i] * b3[i];
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

}  // namespace

namespace simd {
DotRows4F64 avx2_dot4_f64() { return &dot4_f64; }
DotRows4F32 avx2_dot4_f32() { return &dot4_f32; }
}  // namespace simd
}  // namespace mle

#else  // not x86-64: no AVX2 kernels

namespace mle {
namespace simd {
DotRows4F64 avx2_dot4_f64() { return nullptr; }
DotRows4F32 avx2_dot4_f32() { return nullptr; }
}  // namespace simd
}  // namespace mle

#endif
