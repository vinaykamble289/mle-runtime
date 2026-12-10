// Core utilities: dtypes, errors, tensors, memory accounting, CRC-32, CPU detection.
#include "mle/runtime.hpp"
#include "internal.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_MSC_VER)
#include <intrin.h>
#include <malloc.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace mle {

void fail(ErrorCode code, const std::string& msg) { throw Error(code, msg); }

size_t dtype_size(DType d) {
    switch (d) {
        case DType::F32: case DType::I32: return 4;
        case DType::F64: case DType::I64: return 8;
        case DType::F16: case DType::BF16: case DType::I16: return 2;
        case DType::I8: case DType::U8: case DType::BOOL: return 1;
    }
    fail(ErrorCode::InvalidArgument, "invalid dtype");
}

const char* dtype_name(DType d) {
    switch (d) {
        case DType::F32: return "float32"; case DType::F64: return "float64";
        case DType::F16: return "float16"; case DType::BF16: return "bfloat16";
        case DType::I8: return "int8"; case DType::U8: return "uint8"; case DType::I16: return "int16";
        case DType::I32: return "int32"; case DType::I64: return "int64"; case DType::BOOL: return "bool";
    }
    return "invalid";
}

bool dtype_valid(uint8_t code) { return code >= 1 && code <= 10; }

// ---------------------------------------------------------------- Tensor
int64_t Tensor::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) fail(ErrorCode::Internal, "negative dimension");
        n = detail::checked_mul(n, d);
    }
    return n;
}

namespace {
void* aligned_alloc64(size_t n) {
    if (n == 0) n = 64;
#if defined(_MSC_VER) || defined(__MINGW32__)
    void* p = _aligned_malloc(n, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, n) != 0) p = nullptr;
#endif
    if (!p) fail(ErrorCode::ResourceLimit, "out of memory allocating " + std::to_string(n) + " bytes");
    return p;
}
void aligned_free64(void* p) {
#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

Tensor Tensor::allocate(DType dtype, std::vector<int64_t> shape, MemoryAccountant* acc) {
    Tensor t;
    t.dtype = dtype;
    t.shape = std::move(shape);
    size_t bytes = detail::checked_mul_size(static_cast<size_t>(t.numel()), dtype_size(dtype));
    if (acc) acc->acquire(bytes);
    void* p = nullptr;
    try {
        p = aligned_alloc64(bytes);
    } catch (...) {
        if (acc) acc->release(bytes);
        throw;
    }
    std::memset(p, 0, bytes);
    t.data = p;
    std::shared_ptr<void> token = acc ? acc->release_token() : nullptr;
    t.owner = std::shared_ptr<const void>(p, [token, bytes](const void* q) {
        aligned_free64(const_cast<void*>(q));
        if (token) MemoryAccountant::release_with(token, bytes);
    });
    t.session_owned = true;
    return t;
}

Tensor Tensor::borrow(DType dtype, std::vector<int64_t> shape, const void* data) {
    Tensor t;
    t.dtype = dtype;
    t.shape = std::move(shape);
    t.data = data;
    (void)t.numel();
    return t;
}

Tensor Tensor::reshaped(std::vector<int64_t> s) const {
    Tensor t = *this;
    t.shape = std::move(s);
    if (t.numel() != numel()) fail(ErrorCode::Internal, "reshape changes element count");
    return t;
}

// ------------------------------------------------------- MemoryAccountant
struct MemoryAccountant::Impl {
    std::atomic<size_t> cur{0}, peak{0};
};
std::shared_ptr<MemoryAccountant::Impl> MemoryAccountant::make_impl() { return std::make_shared<Impl>(); }

void MemoryAccountant::acquire(size_t n) {
    size_t now = impl_->cur.fetch_add(n) + n;
    if (limit_ && now > limit_) {
        impl_->cur.fetch_sub(n);
        fail(ErrorCode::ResourceLimit, "memory limit of " + std::to_string(limit_) +
             " bytes exceeded (requested " + std::to_string(n) + " more bytes)");
    }
    size_t p = impl_->peak.load();
    while (now > p && !impl_->peak.compare_exchange_weak(p, now)) {}
}
void MemoryAccountant::release(size_t n) noexcept { impl_->cur.fetch_sub(n); }
size_t MemoryAccountant::current() const noexcept { return impl_->cur.load(); }
size_t MemoryAccountant::peak() const noexcept { return impl_->peak.load(); }
void MemoryAccountant::reset_peak() noexcept { impl_->peak.store(impl_->cur.load()); }
std::shared_ptr<void> MemoryAccountant::release_token() const { return impl_; }
void MemoryAccountant::release_with(const std::shared_ptr<void>& token, size_t n) noexcept {
    static_cast<Impl*>(token.get())->cur.fetch_sub(n);
}

// ----------------------------------------------------------------- CRC-32
// IEEE 802.3 polynomial (reflected 0xEDB88320) — identical to zlib.crc32.
uint32_t crc32(const void* data, size_t n, uint32_t prev) {
    static uint32_t table[8][256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i)
            for (int t = 1; t < 8; ++t) table[t][i] = (table[t - 1][i] >> 8) ^ table[0][table[t - 1][i] & 0xFF];
    });
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~prev;
    while (n >= 8) {  // slicing-by-8
        uint32_t a = c ^ (uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24);
        uint32_t b = uint32_t(p[4]) | uint32_t(p[5]) << 8 | uint32_t(p[6]) << 16 | uint32_t(p[7]) << 24;
        c = table[7][a & 0xFF] ^ table[6][(a >> 8) & 0xFF] ^ table[5][(a >> 16) & 0xFF] ^ table[4][a >> 24] ^
            table[3][b & 0xFF] ^ table[2][(b >> 8) & 0xFF] ^ table[1][(b >> 16) & 0xFF] ^ table[0][b >> 24];
        p += 8;
        n -= 8;
    }
    while (n--) c = table[0][(c ^ *p++) & 0xFF] ^ (c >> 8);
    return ~c;
}

// ------------------------------------------------------------ CPU features
const CpuFeatures& cpu_features() {
    static CpuFeatures f = [] {
        CpuFeatures c;
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
        c.arch = (sizeof(void*) == 8) ? "x86_64" : "x86";
        unsigned r1[4] = {0, 0, 0, 0}, r7[4] = {0, 0, 0, 0};
        unsigned maxleaf = 0;
#if defined(_MSC_VER)
        int t[4];
        __cpuid(t, 0); maxleaf = static_cast<unsigned>(t[0]);
        __cpuid(t, 1); for (int i = 0; i < 4; ++i) r1[i] = static_cast<unsigned>(t[i]);
        if (maxleaf >= 7) { __cpuidex(t, 7, 0); for (int i = 0; i < 4; ++i) r7[i] = static_cast<unsigned>(t[i]); }
#else
        unsigned a, b, cc, d;
        __cpuid(0, a, b, cc, d); maxleaf = a;
        __cpuid(1, r1[0], r1[1], r1[2], r1[3]);
        if (maxleaf >= 7) __cpuid_count(7, 0, r7[0], r7[1], r7[2], r7[3]);
#endif
        c.sse2 = (r1[3] >> 26) & 1;
        c.sse41 = (r1[2] >> 19) & 1;
        bool osxsave = (r1[2] >> 27) & 1;
        bool avx_hw = (r1[2] >> 28) & 1;
        bool fma_hw = (r1[2] >> 12) & 1;
        unsigned long long xcr0 = 0;
        if (osxsave) {
#if defined(_MSC_VER)
            xcr0 = _xgetbv(0);
#else
            unsigned lo, hi;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
        }
        bool ymm_ok = (xcr0 & 0x6) == 0x6;           // OS saves XMM+YMM state
        bool zmm_ok = (xcr0 & 0xE6) == 0xE6;         // and opmask/ZMM state
        c.avx = avx_hw && ymm_ok;
        c.fma = fma_hw && ymm_ok;
        c.avx2 = c.avx && ((r7[1] >> 5) & 1);
        c.avx512f = zmm_ok && ((r7[1] >> 16) & 1);
#elif defined(__aarch64__) || defined(_M_ARM64)
        c.arch = "arm64";
        c.neon = true;  // Advanced SIMD is mandatory on AArch64
#else
        c.arch = "other";
#endif
        return c;
    }();
    return f;
}

}  // namespace mle
