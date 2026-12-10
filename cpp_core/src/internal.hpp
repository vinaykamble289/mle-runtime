// Internal helpers shared by the native runtime implementation (not installed).
#pragma once

#include "mle/runtime.hpp"

#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

namespace mle {
namespace detail {

inline int64_t checked_mul(int64_t a, int64_t b) {
    if (a < 0 || b < 0) fail(ErrorCode::Inference, "negative size");
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a)
        fail(ErrorCode::ResourceLimit, "size computation overflows int64");
    return a * b;
}
inline size_t checked_mul_size(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        fail(ErrorCode::ResourceLimit, "size computation overflows size_t");
    return a * b;
}
inline uint64_t checked_add_u64(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) fail(ErrorCode::Format, "offset arithmetic overflows");
    return a + b;
}

}  // namespace detail

// Fixed-size worker pool. parallel_for splits [0, n) into contiguous chunks;
// chunk boundaries never affect results because every kernel computes each
// output element independently (deterministic regardless of thread count).
class ThreadPool {
public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    int size() const { return static_cast<int>(workers_.size()) + 1; }
    void parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)>& fn);

private:
    void worker_loop();
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int64_t, int64_t)>* job_ = nullptr;
    int64_t n_ = 0, chunk_ = 0, next_ = 0;
    int active_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
    std::mutex run_mu_;  // one parallel_for at a time per pool
};

struct KernelContext {
    const Node& node;
    ThreadPool* pool;
    MemoryAccountant* mem;
    bool simd;
    Tensor alloc(DType d, std::vector<int64_t> shape) const { return Tensor::allocate(d, std::move(shape), mem); }
    void parallel_for(int64_t n, int64_t min_chunk, const std::function<void(int64_t, int64_t)>& fn) const {
        if (pool && pool->size() > 1 && n >= 2 * min_chunk) pool->parallel_for(n, min_chunk, fn);
        else if (n > 0) fn(0, n);
    }
};

using KernelFn = void (*)(const KernelContext&, const std::vector<const Tensor*>&, std::vector<Tensor>&);

struct KernelInfo {
    KernelFn fn;
    int min_inputs, max_inputs, num_outputs;
    void (*validate_static)(const Node&, const std::vector<const Tensor*>& consts);  // may be null
};

const KernelInfo* find_kernel(const std::string& op_type);
const std::map<std::string, KernelInfo>& kernel_table();

// SIMD dot products (defined in kernels_avx2.cpp on x86-64; null elsewhere).
namespace simd {
using DotRows4F64 = void (*)(const double* a, const double* b0, const double* b1, const double* b2,
                             const double* b3, int64_t k, double* out4);
using DotRows4F32 = void (*)(const float* a, const float* b0, const float* b1, const float* b2,
                             const float* b3, int64_t k, float* out4);
DotRows4F64 avx2_dot4_f64();
DotRows4F32 avx2_dot4_f32();
}  // namespace simd

}  // namespace mle
