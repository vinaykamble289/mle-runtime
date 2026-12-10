// Native CPU kernels for opset mle:1. Semantics mirror the NumPy reference
// kernels in mle_runtime/ops/registry.py (the specification); see
// docs/specifications/operators.md.
#include "internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace mle {
namespace {

using Ins = std::vector<const Tensor*>;
using Outs = std::vector<Tensor>;

[[noreturn]] void kfail(const KernelContext& c, const std::string& m) {
    fail(ErrorCode::Inference, c.node.op_type + (c.node.name.empty() ? "" : " '" + c.node.name + "'") + ": " + m);
}

std::string shp(const std::vector<int64_t>& s) {
    std::string r = "(";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + (s.size() == 1 ? ",)" : ")");
}

void need(const KernelContext& c, const Tensor& t, std::initializer_list<DType> ok) {
    for (DType d : ok)
        if (t.dtype == d) return;
    kfail(c, std::string("dtype ") + dtype_name(t.dtype) + " is not supported");
}
void same_dtype(const KernelContext& c, const Tensor& a, const Tensor& b) {
    if (a.dtype != b.dtype)
        kfail(c, std::string("inputs must share one dtype, got ") + dtype_name(a.dtype) + " and " + dtype_name(b.dtype));
}
int64_t norm_axis(const KernelContext& c, int64_t axis, int64_t rank) {
    int64_t r = std::max<int64_t>(rank, 1);
    if (axis < -rank || axis >= r) kfail(c, "axis " + std::to_string(axis) + " out of range for rank " + std::to_string(rank));
    return ((axis % r) + r) % r;
}
int64_t prod(const std::vector<int64_t>& s, size_t b, size_t e) {
    int64_t p = 1;
    for (size_t i = b; i < e && i < s.size(); ++i) p = detail::checked_mul(p, s[i]);
    return p;
}

// ------------------------------------------------------------ broadcasting
std::vector<int64_t> broadcast_shape(const KernelContext& c, const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    size_t r = std::max(a.size(), b.size());
    std::vector<int64_t> out(r);
    for (size_t i = 0; i < r; ++i) {
        int64_t x = i < r - a.size() ? 1 : a[i - (r - a.size())];
        int64_t y = i < r - b.size() ? 1 : b[i - (r - b.size())];
        if (x == y || y == 1) out[i] = x;
        else if (x == 1) out[i] = y;
        else kfail(c, "shapes " + shp(a) + " and " + shp(b) + " are not broadcastable");
    }
    return out;
}
// Element strides of `in` aligned to `out` (0 on broadcast dimensions).
std::vector<int64_t> bstrides(const std::vector<int64_t>& in, const std::vector<int64_t>& out) {
    std::vector<int64_t> st(out.size(), 0);
    int64_t s = 1;
    for (size_t k = 0; k < in.size(); ++k) {
        size_t i = in.size() - 1 - k, o = out.size() - 1 - k;
        st[o] = in[i] == 1 ? 0 : s;
        s *= in[i];
    }
    return st;
}

// Calls fn(out_offset, offsets[N], inner_len, inner_strides[N]) for each row of the output.
template <size_t N, class Fn>
void broadcast_rows(const KernelContext& c, const std::vector<int64_t>& out_shape,
                    const std::array<std::vector<int64_t>, N>& st, Fn fn) {
    size_t r = out_shape.size();
    int64_t inner = r ? out_shape[r - 1] : 1;
    int64_t outer = r ? prod(out_shape, 0, r - 1) : 1;
    if (inner == 0 || outer == 0) return;
    std::array<int64_t, N> ist;
    for (size_t k = 0; k < N; ++k) ist[k] = r ? st[k][r - 1] : 0;
    c.parallel_for(outer, std::max<int64_t>(1, 16384 / std::max<int64_t>(inner, 1)), [&](int64_t b, int64_t e) {
        for (int64_t o = b; o < e; ++o) {
            std::array<int64_t, N> off{};
            int64_t rem = o;
            for (size_t d = r - 1; d-- > 0;) {
                int64_t idx = rem % out_shape[d];
                rem /= out_shape[d];
                for (size_t k = 0; k < N; ++k) off[k] += idx * st[k][d];
            }
            fn(o * inner, off, inner, ist);
        }
    });
}

// ----------------------------------------------------------- unary kernels
template <class T> T sigmoid(T x) {
    if (x >= T(0)) return T(1) / (T(1) + std::exp(-x));
    T e = std::exp(x);
    return e / (T(1) + e);
}
template <class T> T softplus(T x) { return x > T(0) ? x + std::log1p(std::exp(-std::fabs(x))) : std::log1p(std::exp(x)); }
template <class T> T erf_t(T x) { return static_cast<T>(std::erf(static_cast<double>(x))); }

enum class U { Neg, Abs, Exp, Log, Sqrt, Recip, Floor, Ceil, Relu, Sigmoid, Tanh, Erf, Gelu, GeluTanh, Leaky, Elu, Selu,
               Softplus, Silu, Mish, Clip };

template <class T> T apply_u(U op, T x, double a, double b) {
    switch (op) {
        case U::Neg: return -x;
        case U::Abs: return x < T(0) ? -x : x;
        case U::Exp: return std::exp(x);
        case U::Log: return std::log(x);
        case U::Sqrt: return std::sqrt(x);
        case U::Recip: return T(1) / x;
        case U::Floor: return std::floor(x);
        case U::Ceil: return std::ceil(x);
        case U::Relu: return (x != x) ? x : (x > T(0) ? x : T(0));
        case U::Sigmoid: return sigmoid(x);
        case U::Tanh: return std::tanh(x);
        case U::Erf: return erf_t(x);
        case U::Gelu: return T(0.5) * x * (T(1) + erf_t(x / T(1.4142135623730951)));
        case U::GeluTanh: {
            // 0.5*x*(1 + tanh(u)) == x * sigmoid(2u); the latter avoids cancellation for x << 0.
            const T k = T(0.7978845608028654);  // sqrt(2/pi)
            return x * sigmoid(T(2) * k * (x + T(0.044715) * x * x * x));
        }
        case U::Leaky: return x >= T(0) ? x : x * T(a);
        case U::Elu: return x > T(0) ? x : T(a) * std::expm1(x);
        case U::Selu: return T(b) * (x > T(0) ? x : T(a) * std::expm1(x));
        case U::Softplus: return softplus(x);
        case U::Silu: return x * sigmoid(x);
        case U::Mish: return x * std::tanh(softplus(x));
        case U::Clip: return (x != x) ? x : std::min(std::max(x, T(a)), T(b));
    }
    return x;
}

template <U OP> void k_unary(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    bool int_ok = (OP == U::Neg || OP == U::Abs);
    if (x.dtype == DType::I64 && int_ok) {
        Tensor y = c.alloc(DType::I64, x.shape);
        const int64_t* p = x.ptr<int64_t>();
        int64_t* q = y.mutable_ptr<int64_t>();
        for (int64_t i = 0, n = x.numel(); i < n; ++i)
            q[i] = static_cast<int64_t>(OP == U::Neg ? (0ull - static_cast<uint64_t>(p[i]))
                                                      : (p[i] < 0 ? 0ull - static_cast<uint64_t>(p[i]) : static_cast<uint64_t>(p[i])));
        out[0] = std::move(y);
        return;
    }
    need(c, x, {DType::F32, DType::F64});
    double a = 0, b = 0;
    U op = OP;
    if (OP == U::Leaky) a = c.node.attr_float("alpha", 0.01);
    if (OP == U::Elu) a = c.node.attr_float("alpha", 1.0);
    if (OP == U::Selu) { a = c.node.attr_float("alpha", 1.6732632423543772); b = c.node.attr_float("gamma", 1.0507009873554805); }
    if (OP == U::Clip) { a = c.node.attr_float("min", -INFINITY); b = c.node.attr_float("max", INFINITY); }
    if (OP == U::Gelu) {
        std::string m = c.node.attr_string("approximate", "none");
        if (m == "tanh") op = U::GeluTanh;
        else if (m != "none") kfail(c, "approximate must be 'none' or 'tanh'");
    }
    Tensor y = c.alloc(x.dtype, x.shape);
    int64_t n = x.numel();
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* p = x.ptr<T>();
        T* q = y.mutable_ptr<T>();
        c.parallel_for(n, 8192, [&](int64_t b0, int64_t e0) {
            for (int64_t i = b0; i < e0; ++i) q[i] = apply_u<T>(op, p[i], a, b);
        });
    };
    if (x.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else run(static_cast<double*>(nullptr));
    out[0] = std::move(y);
}

template <bool INF> void k_isnan(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    need(c, x, {DType::F32, DType::F64});
    Tensor y = c.alloc(DType::BOOL, x.shape);
    uint8_t* q = y.mutable_ptr<uint8_t>();
    int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) {
        double v = x.dtype == DType::F32 ? double(x.ptr<float>()[i]) : x.ptr<double>()[i];
        q[i] = INF ? uint8_t(std::isinf(v)) : uint8_t(std::isnan(v));
    }
    out[0] = std::move(y);
}

void k_not(const KernelContext& c, const Ins& in, Outs& out) {
    need(c, *in[0], {DType::BOOL});
    Tensor y = c.alloc(DType::BOOL, in[0]->shape);
    for (int64_t i = 0, n = in[0]->numel(); i < n; ++i) y.mutable_ptr<uint8_t>()[i] = !in[0]->ptr<uint8_t>()[i];
    out[0] = std::move(y);
}

// ---------------------------------------------------------- binary kernels
enum class B { Add, Sub, Mul, Div, Pow, Max, Min, Gt, Lt, Eq, Ge, Le, And, Or };

template <class T> struct BinOp {
    static T arith(const KernelContext& c, B op, T a, T b) {
        switch (op) {
            case B::Add: return a + b;
            case B::Sub: return a - b;
            case B::Mul: return a * b;
            case B::Div: return a / b;
            case B::Pow: return std::pow(a, b);
            case B::Max: return (a != a || b != b) ? (a != a ? a : b) : (a > b ? a : b);
            case B::Min: return (a != a || b != b) ? (a != a ? a : b) : (a < b ? a : b);
            default: kfail(c, "internal: bad arithmetic op");
        }
    }
};
template <> struct BinOp<int64_t> {
    static int64_t arith(const KernelContext& c, B op, int64_t a, int64_t b) {
        uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
        switch (op) {
            case B::Add: return static_cast<int64_t>(ua + ub);  // wraps like NumPy
            case B::Sub: return static_cast<int64_t>(ua - ub);
            case B::Mul: return static_cast<int64_t>(ua * ub);
            case B::Div:
                if (b == 0) kfail(c, "integer division by zero");
                if (a == std::numeric_limits<int64_t>::min() && b == -1) return a;
                return a / b;  // truncation toward zero
            case B::Max: return a > b ? a : b;
            case B::Min: return a < b ? a : b;
            default: kfail(c, "operator not defined for int64");
        }
    }
};

template <B OP> void k_binary(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &a = *in[0], &b = *in[1];
    constexpr bool cmp = OP == B::Gt || OP == B::Lt || OP == B::Eq || OP == B::Ge || OP == B::Le;
    constexpr bool logic = OP == B::And || OP == B::Or;
    same_dtype(c, a, b);
    if (logic) need(c, a, {DType::BOOL});
    else if (OP == B::Pow) need(c, a, {DType::F32, DType::F64});
    else if (OP == B::Eq) need(c, a, {DType::F32, DType::F64, DType::I64, DType::BOOL});
    else need(c, a, {DType::F32, DType::F64, DType::I64});
    auto oshape = broadcast_shape(c, a.shape, b.shape);
    Tensor y = c.alloc((cmp || logic) ? DType::BOOL : a.dtype, oshape);
    std::array<std::vector<int64_t>, 2> st{bstrides(a.shape, oshape), bstrides(b.shape, oshape)};
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* pa = a.ptr<T>();
        const T* pb = b.ptr<T>();
        broadcast_rows<2>(c, oshape, st, [&](int64_t o, const std::array<int64_t, 2>& off, int64_t n,
                                             const std::array<int64_t, 2>& is) {
            const T* x = pa + off[0];
            const T* z = pb + off[1];
            if constexpr (cmp || logic) {
                uint8_t* q = y.mutable_ptr<uint8_t>() + o;
                for (int64_t j = 0; j < n; ++j) {
                    T u = x[j * is[0]], v = z[j * is[1]];
                    bool r = false;
                    switch (OP) {
                        case B::Gt: r = u > v; break;
                        case B::Lt: r = u < v; break;
                        case B::Eq: r = u == v; break;
                        case B::Ge: r = u >= v; break;
                        case B::Le: r = u <= v; break;
                        case B::And: r = (u != 0) && (v != 0); break;
                        case B::Or: r = (u != 0) || (v != 0); break;
                        default: break;
                    }
                    q[j] = r;
                }
            } else {
                T* q = y.mutable_ptr<T>() + o;
                for (int64_t j = 0; j < n; ++j) q[j] = BinOp<T>::arith(c, OP, x[j * is[0]], z[j * is[1]]);
            }
        });
    };
    switch (a.dtype) {
        case DType::F32: run(static_cast<float*>(nullptr)); break;
        case DType::F64: run(static_cast<double*>(nullptr)); break;
        case DType::I64:
            if constexpr (!logic && OP != B::Pow) run(static_cast<int64_t*>(nullptr));
            break;
        case DType::BOOL:
            if constexpr (cmp || logic) run(static_cast<uint8_t*>(nullptr));
            break;
        default: kfail(c, "unsupported dtype");
    }
    out[0] = std::move(y);
}

void k_where(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &cond = *in[0], &a = *in[1], &b = *in[2];
    need(c, cond, {DType::BOOL});
    same_dtype(c, a, b);
    auto oshape = broadcast_shape(c, broadcast_shape(c, cond.shape, a.shape), b.shape);
    Tensor y = c.alloc(a.dtype, oshape);
    std::array<std::vector<int64_t>, 3> st{bstrides(cond.shape, oshape), bstrides(a.shape, oshape), bstrides(b.shape, oshape)};
    size_t es = dtype_size(a.dtype);
    const uint8_t* pc = cond.ptr<uint8_t>();
    const uint8_t* pa = a.ptr<uint8_t>();
    const uint8_t* pb = b.ptr<uint8_t>();
    uint8_t* q = y.mutable_ptr<uint8_t>();
    broadcast_rows<3>(c, oshape, st, [&](int64_t o, const std::array<int64_t, 3>& off, int64_t n,
                                         const std::array<int64_t, 3>& is) {
        for (int64_t j = 0; j < n; ++j) {
            bool t = pc[off[0] + j * is[0]] != 0;
            const uint8_t* src = t ? pa + (off[1] + j * is[1]) * es : pb + (off[2] + j * is[2]) * es;
            std::memcpy(q + (o + j) * es, src, es);
        }
    });
    out[0] = std::move(y);
}

// -------------------------------------------------------------------- Cast
template <class S, class D> void cast_loop(const KernelContext& c, const S* s, D* d, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        S v = s[i];
        if constexpr (std::is_same<D, uint8_t>::value && std::is_same<S, S>::value) {
            // handled by caller for BOOL
        }
        if constexpr (std::is_floating_point<S>::value && std::is_integral<D>::value) {
            if (!std::isfinite(v)) kfail(c, "cannot cast NaN/Inf to an integer type");
            double t = std::trunc(static_cast<double>(v));
            if (t < static_cast<double>(std::numeric_limits<D>::min()) ||
                t > static_cast<double>(std::numeric_limits<D>::max()))
                kfail(c, "value out of range of the target integer type");
            d[i] = static_cast<D>(t);
        } else {
            d[i] = static_cast<D>(v);
        }
    }
}

void k_cast(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    int64_t to = c.node.attr_int("to", -1);
    if (to < 1 || to > 10 || to == 3 || to == 4) kfail(c, "unsupported target dtype code " + std::to_string(to));
    DType dt = static_cast<DType>(to);
    Tensor y = c.alloc(dt, x.shape);
    int64_t n = x.numel();
    auto from = [&](auto* stag) {
        using S = std::remove_pointer_t<decltype(stag)>;
        const S* s = x.ptr<S>();
        if (dt == DType::BOOL) {
            for (int64_t i = 0; i < n; ++i) y.mutable_ptr<uint8_t>()[i] = s[i] != S(0);
            return;
        }
        switch (dt) {
            case DType::F32: cast_loop(c, s, y.mutable_ptr<float>(), n); break;
            case DType::F64: cast_loop(c, s, y.mutable_ptr<double>(), n); break;
            case DType::I8: cast_loop(c, s, y.mutable_ptr<int8_t>(), n); break;
            case DType::U8: cast_loop(c, s, y.mutable_ptr<uint8_t>(), n); break;
            case DType::I16: cast_loop(c, s, y.mutable_ptr<int16_t>(), n); break;
            case DType::I32: cast_loop(c, s, y.mutable_ptr<int32_t>(), n); break;
            case DType::I64: cast_loop(c, s, y.mutable_ptr<int64_t>(), n); break;
            default: kfail(c, "unsupported target dtype");
        }
    };
    switch (x.dtype) {
        case DType::F32: from(static_cast<float*>(nullptr)); break;
        case DType::F64: from(static_cast<double*>(nullptr)); break;
        case DType::I8: from(static_cast<int8_t*>(nullptr)); break;
        case DType::U8: case DType::BOOL: from(static_cast<uint8_t*>(nullptr)); break;
        case DType::I16: from(static_cast<int16_t*>(nullptr)); break;
        case DType::I32: from(static_cast<int32_t*>(nullptr)); break;
        case DType::I64: from(static_cast<int64_t*>(nullptr)); break;
        default: kfail(c, "unsupported source dtype");
    }
    out[0] = std::move(y);
}

void k_identity(const KernelContext&, const Ins& in, Outs& out) { out[0] = *in[0]; out[0].session_owned = false; }

// ------------------------------------------------------------ linear algebra
template <class T> void transpose2d(const T* src, int64_t rows, int64_t cols, T* dst) {
    const int64_t bs = 32;
    for (int64_t i0 = 0; i0 < rows; i0 += bs)
        for (int64_t j0 = 0; j0 < cols; j0 += bs)
            for (int64_t i = i0; i < std::min(rows, i0 + bs); ++i)
                for (int64_t j = j0; j < std::min(cols, j0 + bs); ++j) dst[j * rows + i] = src[i * cols + j];
}

template <class T> T dot_scalar(const T* a, const T* b, int64_t k) {
    T s = T(0);
    for (int64_t i = 0; i < k; ++i) s += a[i] * b[i];
    return s;
}

// Y[i, j] = dot(A[i, :], Bt[j, :]) for i in [rb, re). Uses SIMD 4-column blocks when enabled.
template <class T>
void rows_times_bt(const KernelContext& c, const T* A, const T* Bt, int64_t rb, int64_t re, int64_t N, int64_t K,
                   const std::function<void(int64_t, int64_t, T)>& emit) {
    void (*d4)(const T*, const T*, const T*, const T*, const T*, int64_t, T*) = nullptr;
    if (c.simd) {
        if constexpr (std::is_same<T, double>::value) d4 = simd::avx2_dot4_f64();
        else d4 = simd::avx2_dot4_f32();
    }
    for (int64_t i = rb; i < re; ++i) {
        const T* a = A + i * K;
        int64_t j = 0;
        if (d4) {
            T r[4];
            for (; j + 4 <= N; j += 4) {
                d4(a, Bt + j * K, Bt + (j + 1) * K, Bt + (j + 2) * K, Bt + (j + 3) * K, K, r);
                for (int q = 0; q < 4; ++q) emit(i, j + q, r[q]);
            }
        }
        for (; j < N; ++j) emit(i, j, dot_scalar(a, Bt + j * K, K));
    }
}

void k_gemm(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &A = *in[0], &Bm = *in[1];
    const Tensor* C = in.size() > 2 ? in[2] : nullptr;
    need(c, A, {DType::F32, DType::F64});
    same_dtype(c, A, Bm);
    if (C) same_dtype(c, A, *C);
    if (A.rank() != 2 || Bm.rank() != 2) kfail(c, "A and B must be rank 2");
    bool ta = c.node.attr_int("transA", 0) != 0, tb = c.node.attr_int("transB", 0) != 0;
    double alpha = c.node.attr_float("alpha", 1.0), beta = c.node.attr_float("beta", 1.0);
    int64_t M = ta ? A.shape[1] : A.shape[0], K = ta ? A.shape[0] : A.shape[1];
    int64_t Kb = tb ? Bm.shape[1] : Bm.shape[0], N = tb ? Bm.shape[0] : Bm.shape[1];
    if (K != Kb) kfail(c, "inner dimensions differ: " + shp(A.shape) + " x " + shp(Bm.shape));
    std::vector<int64_t> oshape{M, N};
    std::vector<int64_t> cst;
    if (C) {
        auto bs = broadcast_shape(c, C->shape, oshape);
        if (bs != oshape) kfail(c, "C of shape " + shp(C->shape) + " cannot broadcast to " + shp(oshape));
        cst = bstrides(C->shape, oshape);
    }
    Tensor Y = c.alloc(A.dtype, oshape);
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        std::vector<T> at, bt;
        const T* Ap = A.ptr<T>();
        if (ta) { at.resize(size_t(M * K)); transpose2d(A.ptr<T>(), K, M, at.data()); Ap = at.data(); }
        const T* Bt = Bm.ptr<T>();
        if (!tb) { bt.resize(size_t(N * K)); transpose2d(Bm.ptr<T>(), K, N, bt.data()); Bt = bt.data(); }
        T* y = Y.mutable_ptr<T>();
        const T* cp = C ? C->ptr<T>() : nullptr;
        const T ta_ = T(alpha), tb_ = T(beta);
        int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(1, N * K));
        c.parallel_for(M, grain, [&](int64_t b, int64_t e) {
            rows_times_bt<T>(c, Ap, Bt, b, e, N, K, [&](int64_t i, int64_t j, T v) {
                if (alpha != 1.0) v = v * ta_;
                if (cp) {
                    T cv = cp[i * cst[0] + j * cst[1]];
                    v = v + (beta != 1.0 ? cv * tb_ : cv);
                }
                y[i * N + j] = v;
            });
        });
    };
    if (A.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else run(static_cast<double*>(nullptr));
    out[0] = std::move(Y);
}

void k_matmul(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &A0 = *in[0], &B0 = *in[1];
    need(c, A0, {DType::F32, DType::F64});
    same_dtype(c, A0, B0);
    if (A0.rank() == 0 || B0.rank() == 0) kfail(c, "scalars are not allowed");
    std::vector<int64_t> as = A0.shape, bs = B0.shape;
    bool a1 = as.size() == 1, b1 = bs.size() == 1;
    if (a1) as.insert(as.begin(), 1);
    if (b1) bs.push_back(1);
    int64_t M = as[as.size() - 2], K = as.back(), Kb = bs[bs.size() - 2], N = bs.back();
    if (K != Kb) kfail(c, "inner dimensions differ: " + shp(A0.shape) + " x " + shp(B0.shape));
    std::vector<int64_t> ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
    std::vector<int64_t> batch = broadcast_shape(c, ab, bb);
    auto sa = bstrides(ab, batch), sb = bstrides(bb, batch);
    int64_t nb = prod(batch, 0, batch.size());
    std::vector<int64_t> oshape = batch;
    if (!a1) oshape.push_back(M);
    if (!b1) oshape.push_back(N);
    Tensor Y = c.alloc(A0.dtype, oshape);
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* pa = A0.ptr<T>();
        const T* pb = B0.ptr<T>();
        T* y = Y.mutable_ptr<T>();
        int64_t nbb = prod(bb, 0, bb.size());
        // Pre-transpose each distinct B matrix once.
        std::vector<T> bt(size_t(detail::checked_mul(detail::checked_mul(nbb, N), K)));
        for (int64_t q = 0; q < nbb; ++q) transpose2d(pb + q * K * N, K, N, bt.data() + q * N * K);
        c.parallel_for(nb * M, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, N * K)), [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) {
                int64_t bi = r / M, i = r % M;
                int64_t oa = 0, ob = 0, rem = bi;
                for (size_t d = batch.size(); d-- > 0;) {
                    int64_t idx = rem % batch[d];
                    rem /= batch[d];
                    oa += idx * sa[d];
                    ob += idx * sb[d];
                }
                const T* Ab = pa + oa * M * K;
                const T* Bt = bt.data() + ob * N * K;
                rows_times_bt<T>(c, Ab, Bt, i, i + 1, N, K, [&](int64_t, int64_t j, T v) { y[(bi * M + i) * N + j] = v; });
            }
        });
    };
    if (A0.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else run(static_cast<double*>(nullptr));
    out[0] = std::move(Y);
}

void k_sqdist(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &A = *in[0], &Bm = *in[1];
    need(c, A, {DType::F32, DType::F64});
    same_dtype(c, A, Bm);
    if (A.rank() != 2 || Bm.rank() != 2 || A.shape[1] != Bm.shape[1]) kfail(c, "expects A[N,D], B[M,D]");
    int64_t N = A.shape[0], M = Bm.shape[0], D = A.shape[1];
    Tensor Y = c.alloc(A.dtype, {N, M});
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* a = A.ptr<T>();
        const T* b = Bm.ptr<T>();
        T* y = Y.mutable_ptr<T>();
        c.parallel_for(N, std::max<int64_t>(1, 8192 / std::max<int64_t>(1, M * D)), [&](int64_t s, int64_t e) {
            for (int64_t i = s; i < e; ++i)
                for (int64_t j = 0; j < M; ++j) {
                    T acc = T(0);
                    for (int64_t k = 0; k < D; ++k) {
                        T d = a[i * D + k] - b[j * D + k];
                        acc += d * d;
                    }
                    y[i * M + j] = acc;
                }
        });
    };
    if (A.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else run(static_cast<double*>(nullptr));
    out[0] = std::move(Y);
}

// ------------------------------------------------- softmax / arg / reductions
template <bool LOG> void k_softmax(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    need(c, x, {DType::F32, DType::F64});
    int64_t r = int64_t(x.rank());
    int64_t ax = norm_axis(c, c.node.attr_int("axis", -1), r);
    int64_t n = r ? x.shape[size_t(ax)] : 1, outer = prod(x.shape, 0, size_t(ax)), inner = prod(x.shape, size_t(ax) + 1, size_t(r));
    Tensor y = c.alloc(x.dtype, x.shape);
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* p = x.ptr<T>();
        T* q = y.mutable_ptr<T>();
        c.parallel_for(outer * inner, 64, [&](int64_t b, int64_t e) {
            for (int64_t oi = b; oi < e; ++oi) {
                int64_t o = oi / inner, i = oi % inner;
                const T* xs = p + o * n * inner + i;
                T* ys = q + o * n * inner + i;
                T m = -std::numeric_limits<T>::infinity();
                for (int64_t k = 0; k < n; ++k) {
                    T v = xs[k * inner];
                    if (v != v) { m = v; break; }
                    if (v > m) m = v;
                }
                T s = T(0);
                for (int64_t k = 0; k < n; ++k) s += std::exp(xs[k * inner] - m);
                if (LOG) {
                    T ls = std::log(s);
                    for (int64_t k = 0; k < n; ++k) ys[k * inner] = (xs[k * inner] - m) - ls;
                } else {
                    for (int64_t k = 0; k < n; ++k) ys[k * inner] = std::exp(xs[k * inner] - m) / s;
                }
            }
        });
    };
    if (x.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else run(static_cast<double*>(nullptr));
    out[0] = std::move(y);
}

template <bool MAX> void k_arg(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    need(c, x, {DType::F32, DType::F64, DType::I64});
    int64_t r = int64_t(x.rank());
    int64_t ax = norm_axis(c, c.node.attr_int("axis", -1), r);
    bool keep = c.node.attr_int("keepdims", 0) != 0;
    int64_t n = r ? x.shape[size_t(ax)] : 1, outer = prod(x.shape, 0, size_t(ax)), inner = prod(x.shape, size_t(ax) + 1, size_t(r));
    if (n == 0) kfail(c, "reduction over an empty axis");
    std::vector<int64_t> os;
    for (int64_t d = 0; d < r; ++d)
        if (d != ax) os.push_back(x.shape[size_t(d)]);
        else if (keep) os.push_back(1);
    Tensor y = c.alloc(DType::I64, os);
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* p = x.ptr<T>();
        int64_t* q = y.mutable_ptr<int64_t>();
        for (int64_t o = 0; o < outer; ++o)
            for (int64_t i = 0; i < inner; ++i) {
                const T* xs = p + o * n * inner + i;
                int64_t best = 0;
                T bv = xs[0];
                if (!(bv != bv)) {
                    for (int64_t k = 1; k < n; ++k) {
                        T v = xs[k * inner];
                        if (v != v) { best = k; break; }  // NaN wins (NumPy semantics)
                        if (MAX ? v > bv : v < bv) { bv = v; best = k; }
                    }
                }
                q[o * inner + i] = best;
            }
    };
    if (x.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else if (x.dtype == DType::F64) run(static_cast<double*>(nullptr));
    else run(static_cast<int64_t*>(nullptr));
    out[0] = std::move(y);
}

enum class R { Sum, Mean, Max, Min, Prod };

template <R OP> void k_reduce(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    if (OP == R::Mean) need(c, x, {DType::F32, DType::F64});
    else need(c, x, {DType::F32, DType::F64, DType::I64});
    int64_t r = int64_t(x.rank());
    std::vector<int64_t> axes = c.node.attr_ints("axes");
    std::vector<bool> red(size_t(r), axes.empty());
    for (int64_t a : axes) {
        int64_t k = norm_axis(c, a, r);
        if (red[size_t(k)] && !axes.empty()) {
            // duplicate axes tolerated like numpy? NumPy raises; we follow it.
            kfail(c, "duplicate axis " + std::to_string(a));
        }
        red[size_t(k)] = true;
    }
    bool keep = c.node.attr_int("keepdims", 1) != 0;
    std::vector<int64_t> os, full;
    int64_t count = 1;
    for (int64_t d = 0; d < r; ++d) {
        if (red[size_t(d)]) {
            count *= x.shape[size_t(d)];
            if (keep) os.push_back(1);
            full.push_back(1);
        } else {
            os.push_back(x.shape[size_t(d)]);
            full.push_back(x.shape[size_t(d)]);
        }
    }
    if ((OP == R::Max || OP == R::Min) && count == 0) kfail(c, "reduction over an empty axis");
    Tensor y = c.alloc(x.dtype, os);
    int64_t on = y.numel(), n = x.numel();
    auto ost = bstrides(full, x.shape);  // maps input multi-index -> output offset
    auto run = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        using Acc = typename std::conditional<std::is_integral<T>::value, uint64_t, double>::type;
        std::vector<Acc> acc(static_cast<size_t>(on));
        std::vector<uint8_t> seen(size_t(on), 0);
        for (auto& v : acc) v = (OP == R::Prod) ? Acc(1) : Acc(0);
        const T* p = x.ptr<T>();
        std::vector<int64_t> idx(size_t(r), 0);
        int64_t oo = 0;
        for (int64_t i = 0; i < n; ++i) {
            T v = p[i];
            Acc& a = acc[size_t(oo)];
            switch (OP) {
                case R::Sum: case R::Mean: a += static_cast<Acc>(v); break;
                case R::Prod: a *= static_cast<Acc>(v); break;
                case R::Max: case R::Min: {
                    if constexpr (std::is_integral<T>::value) {
                        int64_t cur = static_cast<int64_t>(a);
                        if (!seen[size_t(oo)] || (OP == R::Max ? v > cur : v < cur)) a = static_cast<Acc>(v);
                    } else {
                        Acc dv = static_cast<Acc>(v);
                        if (!seen[size_t(oo)]) a = dv;
                        else if (a != a) {}            // NaN already propagated
                        else if (dv != dv) a = dv;     // NaN propagates (NumPy semantics)
                        else if (OP == R::Max ? dv > a : dv < a) a = dv;
                    }
                    seen[size_t(oo)] = 1;
                    break;
                }
            }
            for (int64_t d = r - 1; d >= 0; --d) {  // advance multi-index
                oo += ost[size_t(d)];
                if (++idx[size_t(d)] < x.shape[size_t(d)]) break;
                oo -= ost[size_t(d)] * x.shape[size_t(d)];
                idx[size_t(d)] = 0;
            }
        }
        T* q = y.mutable_ptr<T>();
        for (int64_t i = 0; i < on; ++i) {
            if (OP == R::Mean) q[i] = static_cast<T>(acc[size_t(i)] / static_cast<double>(count));
            else if constexpr (std::is_integral<T>::value) q[i] = static_cast<T>(static_cast<int64_t>(acc[size_t(i)]));
            else q[i] = static_cast<T>(acc[size_t(i)]);
        }
    };
    if (x.dtype == DType::F32) run(static_cast<float*>(nullptr));
    else if (x.dtype == DType::F64) run(static_cast<double*>(nullptr));
    else run(static_cast<int64_t*>(nullptr));
    out[0] = std::move(y);
}

// ----------------------------------------------------------------- shape ops
std::vector<int64_t> resolve_reshape(const KernelContext& c, const std::vector<int64_t>& in, const std::vector<int64_t>& spec) {
    std::vector<int64_t> o;
    int64_t infer = -1, known = 1;
    for (size_t i = 0; i < spec.size(); ++i) {
        int64_t s = spec[i];
        if (s == 0) {
            if (i >= in.size()) kfail(c, "0 refers to a missing input dimension");
            o.push_back(in[i]);
        } else if (s == -1) {
            if (infer >= 0) kfail(c, "more than one -1");
            infer = int64_t(i);
            o.push_back(1);
        } else if (s < 0) {
            kfail(c, "invalid dimension " + std::to_string(s));
        } else {
            o.push_back(s);
        }
    }
    for (int64_t d : o) known = detail::checked_mul(known, d);
    int64_t total = prod(in, 0, in.size());
    if (infer >= 0) {
        if (known == 0 || total % known) kfail(c, "cannot reshape " + shp(in) + " to " + shp(spec));
        o[size_t(infer)] = total / known;
    } else if (known != total) {
        kfail(c, "cannot reshape " + shp(in) + " to " + shp(spec));
    }
    return o;
}

Tensor view(const Tensor& x, std::vector<int64_t> s) {
    Tensor t = x.reshaped(std::move(s));
    t.session_owned = false;  // shares memory with its input
    return t;
}

void k_reshape(const KernelContext& c, const Ins& in, Outs& out) {
    std::vector<int64_t> spec;
    if (in.size() > 1 && in[1]) {
        need(c, *in[1], {DType::I64});
        if (in[1]->rank() != 1) kfail(c, "shape input must be rank 1");
        spec.assign(in[1]->ptr<int64_t>(), in[1]->ptr<int64_t>() + in[1]->numel());
    } else {
        spec = c.node.attr_ints("shape");
    }
    out[0] = view(*in[0], resolve_reshape(c, in[0]->shape, spec));
}

void k_flatten(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    int64_t r = int64_t(x.rank()), ax = c.node.attr_int("axis", 1);
    if (ax < 0) ax += r;
    if (ax < 0 || ax > r) kfail(c, "axis out of range");
    out[0] = view(x, {prod(x.shape, 0, size_t(ax)), prod(x.shape, size_t(ax), size_t(r))});
}

void k_unsqueeze(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    auto axes = c.node.attr_ints("axes");
    int64_t r = int64_t(x.rank() + axes.size());
    std::vector<bool> ins(size_t(r), false);
    for (int64_t a : axes) {
        int64_t k = norm_axis(c, a, r);
        if (ins[size_t(k)]) kfail(c, "duplicate axes");
        ins[size_t(k)] = true;
    }
    std::vector<int64_t> s;
    size_t j = 0;
    for (int64_t d = 0; d < r; ++d) s.push_back(ins[size_t(d)] ? 1 : x.shape[j++]);
    out[0] = view(x, s);
}

void k_squeeze(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    auto axes = c.node.attr_ints("axes");
    int64_t r = int64_t(x.rank());
    std::vector<bool> rm(size_t(r), false);
    if (axes.empty()) {
        for (int64_t d = 0; d < r; ++d) rm[size_t(d)] = x.shape[size_t(d)] == 1;
    } else {
        for (int64_t a : axes) {
            int64_t k = norm_axis(c, a, r);
            if (x.shape[size_t(k)] != 1) kfail(c, "dimension " + std::to_string(k) + " is not 1");
            rm[size_t(k)] = true;
        }
    }
    std::vector<int64_t> s;
    for (int64_t d = 0; d < r; ++d)
        if (!rm[size_t(d)]) s.push_back(x.shape[size_t(d)]);
    out[0] = view(x, s);
}

void copy_elem(uint8_t* dst, const uint8_t* src, size_t es) {
    switch (es) {
        case 1: *dst = *src; break;
        case 2: std::memcpy(dst, src, 2); break;
        case 4: std::memcpy(dst, src, 4); break;
        default: std::memcpy(dst, src, 8); break;
    }
}

void k_transpose(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    size_t r = x.rank();
    auto perm = c.node.attr_ints("perm");
    if (perm.empty())
        for (size_t i = 0; i < r; ++i) perm.push_back(int64_t(r - 1 - i));
    if (perm.size() != r) kfail(c, "permutation length differs from rank");
    std::vector<bool> used(r, false);
    for (int64_t p : perm) {
        if (p < 0 || p >= int64_t(r) || used[size_t(p)]) kfail(c, "invalid permutation");
        used[size_t(p)] = true;
    }
    std::vector<int64_t> os(r), ist(r);
    int64_t s = 1;
    for (size_t d = r; d-- > 0;) { ist[d] = s; s *= x.shape[d]; }
    for (size_t d = 0; d < r; ++d) os[d] = x.shape[size_t(perm[d])];
    Tensor y = c.alloc(x.dtype, os);
    size_t es = dtype_size(x.dtype);
    const uint8_t* p = x.ptr<uint8_t>();
    uint8_t* q = y.mutable_ptr<uint8_t>();
    int64_t n = y.numel();
    std::vector<int64_t> idx(r, 0);
    int64_t off = 0;
    for (int64_t i = 0; i < n; ++i) {
        copy_elem(q + size_t(i) * es, p + size_t(off) * es, es);
        for (size_t d = r; d-- > 0;) {
            int64_t step = ist[size_t(perm[d])];
            off += step;
            if (++idx[d] < os[d]) break;
            off -= step * os[d];
            idx[d] = 0;
        }
    }
    out[0] = std::move(y);
}

void k_concat(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& f = *in[0];
    int64_t r = int64_t(f.rank());
    int64_t ax = norm_axis(c, c.node.attr_int("axis", 0), r);
    std::vector<int64_t> os = f.shape;
    os[size_t(ax)] = 0;
    for (const Tensor* t : in) {
        if (t->dtype != f.dtype) kfail(c, "inputs must share one dtype");
        if (int64_t(t->rank()) != r) kfail(c, "inputs must share one rank");
        for (int64_t d = 0; d < r; ++d)
            if (d != ax && t->shape[size_t(d)] != f.shape[size_t(d)]) kfail(c, "non-axis dimensions differ");
        os[size_t(ax)] = detail::checked_mul(1, os[size_t(ax)] + t->shape[size_t(ax)]);
    }
    Tensor y = c.alloc(f.dtype, os);
    size_t es = dtype_size(f.dtype);
    int64_t outer = prod(os, 0, size_t(ax)), inner = prod(os, size_t(ax) + 1, size_t(r));
    uint8_t* q = y.mutable_ptr<uint8_t>();
    int64_t row = os[size_t(ax)] * inner;
    int64_t pos = 0;
    for (const Tensor* t : in) {
        int64_t blk = t->shape[size_t(ax)] * inner;
        for (int64_t o = 0; o < outer; ++o)
            if (blk) std::memcpy(q + size_t(o * row + pos) * es, t->ptr<uint8_t>() + size_t(o * blk) * es, size_t(blk) * es);
        pos += blk;
    }
    out[0] = std::move(y);
}

void k_gather(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor &x = *in[0], &ind = *in[1];
    need(c, ind, {DType::I64, DType::I32});
    int64_t r = int64_t(x.rank());
    int64_t ax = norm_axis(c, c.node.attr_int("axis", 0), r);
    int64_t n = x.shape[size_t(ax)];
    std::vector<int64_t> os(x.shape.begin(), x.shape.begin() + ax);
    os.insert(os.end(), ind.shape.begin(), ind.shape.end());
    os.insert(os.end(), x.shape.begin() + ax + 1, x.shape.end());
    int64_t ni = ind.numel(), outer = prod(x.shape, 0, size_t(ax)), inner = prod(x.shape, size_t(ax) + 1, size_t(r));
    std::vector<int64_t> idx(static_cast<size_t>(ni));
    for (int64_t i = 0; i < ni; ++i) {
        int64_t v = ind.dtype == DType::I64 ? ind.ptr<int64_t>()[i] : ind.ptr<int32_t>()[i];
        if (v < -n || v >= n) kfail(c, "index " + std::to_string(v) + " out of range for axis of size " + std::to_string(n));
        idx[size_t(i)] = v < 0 ? v + n : v;
    }
    Tensor y = c.alloc(x.dtype, os);
    size_t es = dtype_size(x.dtype);
    const uint8_t* p = x.ptr<uint8_t>();
    uint8_t* q = y.mutable_ptr<uint8_t>();
    for (int64_t o = 0; o < outer; ++o)
        for (int64_t i = 0; i < ni; ++i)
            if (inner)
                std::memcpy(q + size_t((o * ni + i) * inner) * es, p + size_t((o * n + idx[size_t(i)]) * inner) * es,
                            size_t(inner) * es);
    out[0] = std::move(y);
}

void k_shape(const KernelContext& c, const Ins& in, Outs& out) {
    Tensor y = c.alloc(DType::I64, {int64_t(in[0]->rank())});
    for (size_t i = 0; i < in[0]->rank(); ++i) y.mutable_ptr<int64_t>()[i] = in[0]->shape[i];
    out[0] = std::move(y);
}

void k_slice(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    auto starts = c.node.attr_ints("starts"), ends = c.node.attr_ints("ends");
    auto axes = c.node.attr_ints("axes"), steps = c.node.attr_ints("steps");
    if (starts.size() != ends.size()) kfail(c, "starts and ends differ in length");
    if (axes.empty())
        for (size_t i = 0; i < starts.size(); ++i) axes.push_back(int64_t(i));
    if (steps.empty()) steps.assign(starts.size(), 1);
    if (axes.size() != starts.size() || steps.size() != starts.size()) kfail(c, "axes/steps length mismatch");
    size_t r = x.rank();
    std::vector<int64_t> st(r, 0), sp(r, 1), os = x.shape;
    const int64_t big = int64_t(1) << 62;
    for (size_t i = 0; i < starts.size(); ++i) {
        int64_t a = norm_axis(c, axes[i], int64_t(r)), n = x.shape[size_t(a)], k = steps[i];
        if (k == 0) kfail(c, "step 0");
        int64_t s = std::max(std::min(starts[i], big), -big), e = std::max(std::min(ends[i], big), -big);
        // Python slice.indices semantics
        if (k > 0) {
            if (s < 0) s += n;
            if (e < 0) e += n;
            s = std::min(std::max(s, int64_t(0)), n);
            e = std::min(std::max(e, int64_t(0)), n);
            os[size_t(a)] = e > s ? (e - s + k - 1) / k : 0;
        } else {
            if (s < 0) s += n;
            if (e < 0) e += n;
            s = std::min(std::max(s, int64_t(-1)), n - 1);
            e = std::min(std::max(e, int64_t(-1)), n - 1);
            os[size_t(a)] = s > e ? (s - e + (-k) - 1) / (-k) : 0;
        }
        st[size_t(a)] = s;
        sp[size_t(a)] = k;
    }
    Tensor y = c.alloc(x.dtype, os);
    size_t es = dtype_size(x.dtype);
    std::vector<int64_t> xs(r);
    int64_t s = 1;
    for (size_t d = r; d-- > 0;) { xs[d] = s; s *= x.shape[d]; }
    int64_t n = y.numel();
    std::vector<int64_t> idx(r, 0);
    const uint8_t* p = x.ptr<uint8_t>();
    uint8_t* q = y.mutable_ptr<uint8_t>();
    for (int64_t i = 0; i < n; ++i) {
        int64_t off = 0;
        for (size_t d = 0; d < r; ++d) off += (st[d] + idx[d] * sp[d]) * xs[d];
        copy_elem(q + size_t(i) * es, p + size_t(off) * es, es);
        for (size_t d = r; d-- > 0;) {
            if (++idx[d] < os[d]) break;
            idx[d] = 0;
        }
    }
    out[0] = std::move(y);
}

// -------------------------------------------------------------- tree ensemble
// inputs: X, nodes(int32 [n,5]), thresholds(f64 [n]), leaf_values(f64 [v]),
//         trees(int32 [t,3]), tree_weights(f64 [t])
void validate_tree_tensors(const Node& node, const std::vector<const Tensor*>& in) {
    auto bad = [&](const std::string& m) { fail(ErrorCode::Graph, "TreeEnsemble '" + node.name + "': " + m); };
    const Tensor *nodes = in[1], *thr = in[2], *leaf = in[3], *trees = in[4], *tw = in[5];
    if (nodes->dtype != DType::I32 || nodes->rank() != 2 || nodes->shape[1] != 5) bad("nodes must be int32 [n, 5]");
    if (thr->dtype != DType::F64 || thr->rank() != 1 || thr->shape[0] != nodes->shape[0]) bad("thresholds must be float64 [n]");
    if (leaf->dtype != DType::F64 || leaf->rank() != 1) bad("leaf_values must be float64 [v]");
    if (trees->dtype != DType::I32 || trees->rank() != 2 || trees->shape[1] != 3) bad("trees must be int32 [t, 3]");
    if (tw->dtype != DType::F64 || tw->rank() != 1 || tw->shape[0] != trees->shape[0]) bad("tree_weights must be float64 [t]");
    int64_t nn = nodes->shape[0], nv = leaf->shape[0], nt = trees->shape[0];
    int64_t n_targets = node.attr_int("n_targets", -1);
    if (n_targets < 1 || n_targets > (1 << 24)) bad("n_targets must be positive");
    if (!node.attr_floats("base_values").empty() && int64_t(node.attr_floats("base_values").size()) != n_targets)
        bad("base_values length must equal n_targets");
    const int32_t* nd = nodes->ptr<int32_t>();
    const int32_t* tr = trees->ptr<int32_t>();
    // Leaf value count per node is taken from its tree; compute max n_out to bound leaves.
    std::vector<int32_t> tree_nout_of_node(size_t(nn), -1);
    for (int64_t t = 0; t < nt; ++t) {
        int32_t root = tr[t * 3], toff = tr[t * 3 + 1], nout = tr[t * 3 + 2];
        if (root < 0 || root >= nn) bad("tree root out of range");
        if (nout < 1 || toff < 0 || int64_t(toff) + nout > n_targets) bad("tree target range invalid");
        // Walk the tree once to tag nodes (children always have larger indices -> terminates).
        std::vector<int32_t> stack{root};
        while (!stack.empty()) {
            int32_t k = stack.back();
            stack.pop_back();
            if (tree_nout_of_node[size_t(k)] != -1 && tree_nout_of_node[size_t(k)] != nout)
                bad("node shared between trees with different output widths");
            if (tree_nout_of_node[size_t(k)] == nout) continue;
            tree_nout_of_node[size_t(k)] = nout;
            const int32_t* r = nd + int64_t(k) * 5;
            int32_t mode = r[3] & 3;
            if (r[3] & ~7) bad("unknown node flags");
            if (mode == 0) {
                if (r[4] < 0 || int64_t(r[4]) + nout > nv) bad("leaf value offset out of range");
            } else {
                if (mode == 3) bad("unknown node mode");
                if (r[0] < 0) bad("negative feature index");
                if (r[1] <= k || r[1] >= nn || r[2] <= k || r[2] >= nn) bad("child index must be greater than parent and in range");
                stack.push_back(r[1]);
                stack.push_back(r[2]);
            }
        }
    }
}

void k_tree_ensemble(const KernelContext& c, const Ins& in, Outs& out) {
    const Tensor& x = *in[0];
    need(c, x, {DType::F32, DType::F64});
    if (x.rank() != 2) kfail(c, "input must be rank 2 [N, F]");
    int64_t n_targets = c.node.attr_int("n_targets", -1);
    bool avg = c.node.attr_int("aggregate", 0) == 1;
    bool cast32 = c.node.attr_int("cast_input_float32", 0) != 0;
    auto base = c.node.attr_floats("base_values");
    const int32_t* nd = in[1]->ptr<int32_t>();
    const double* thr = in[2]->ptr<double>();
    const double* lv = in[3]->ptr<double>();
    const int32_t* tr = in[4]->ptr<int32_t>();
    const double* tw = in[5]->ptr<double>();
    int64_t nn = in[1]->shape[0], nt = in[4]->shape[0];
    int64_t N = x.shape[0], F = x.shape[1];
    int32_t max_feat = -1;
    for (int64_t k = 0; k < nn; ++k)
        if ((nd[k * 5 + 3] & 3) != 0) max_feat = std::max(max_feat, nd[k * 5]);
    if (max_feat >= F)
        kfail(c, "model uses feature " + std::to_string(max_feat) + " but input has " + std::to_string(F) + " columns");
    Tensor y = c.alloc(DType::F64, {N, n_targets});
    double* q = y.mutable_ptr<double>();
    c.parallel_for(N, 8, [&](int64_t b, int64_t e) {
        std::vector<double> row(static_cast<size_t>(F));
        for (int64_t i = b; i < e; ++i) {
            for (int64_t f = 0; f < F; ++f) {
                double v = x.dtype == DType::F32 ? double(x.ptr<float>()[i * F + f]) : x.ptr<double>()[i * F + f];
                row[size_t(f)] = cast32 ? double(static_cast<float>(v)) : v;
            }
            double* acc = q + i * n_targets;
            for (int64_t t = 0; t < nt; ++t) {
                int32_t k = tr[t * 3];
                const int32_t toff = tr[t * 3 + 1], nout = tr[t * 3 + 2];
                for (;;) {
                    const int32_t* r = nd + int64_t(k) * 5;
                    int32_t mode = r[3] & 3;
                    if (mode == 0) {
                        const double* leaf = lv + r[4];
                        for (int32_t o = 0; o < nout; ++o) acc[toff + o] += tw[t] * leaf[o];
                        break;
                    }
                    double v = row[size_t(r[0])];
                    bool left;
                    if (v != v) left = (r[3] & 4) != 0;
                    else left = mode == 1 ? (v <= thr[k]) : (v < thr[k]);
                    k = left ? r[1] : r[2];
                }
            }
            if (avg && nt > 0)
                for (int64_t o = 0; o < n_targets; ++o) acc[o] /= double(nt);
            if (!base.empty())
                for (int64_t o = 0; o < n_targets; ++o) acc[o] += base[size_t(o)];
        }
    });
    out[0] = std::move(y);
}

std::map<std::string, KernelInfo> build_table() {
    std::map<std::string, KernelInfo> t;
    auto add = [&](const char* n, KernelFn f, int lo, int hi, int no = 1, decltype(KernelInfo::validate_static) v = nullptr) {
        t[n] = KernelInfo{f, lo, hi, no, v};
    };
    add("Neg", k_unary<U::Neg>, 1, 1); add("Abs", k_unary<U::Abs>, 1, 1);
    add("Exp", k_unary<U::Exp>, 1, 1); add("Log", k_unary<U::Log>, 1, 1); add("Sqrt", k_unary<U::Sqrt>, 1, 1);
    add("Reciprocal", k_unary<U::Recip>, 1, 1); add("Floor", k_unary<U::Floor>, 1, 1); add("Ceil", k_unary<U::Ceil>, 1, 1);
    add("Relu", k_unary<U::Relu>, 1, 1); add("Sigmoid", k_unary<U::Sigmoid>, 1, 1); add("Tanh", k_unary<U::Tanh>, 1, 1);
    add("Erf", k_unary<U::Erf>, 1, 1); add("Gelu", k_unary<U::Gelu>, 1, 1); add("LeakyRelu", k_unary<U::Leaky>, 1, 1);
    add("Elu", k_unary<U::Elu>, 1, 1); add("Selu", k_unary<U::Selu>, 1, 1); add("Softplus", k_unary<U::Softplus>, 1, 1);
    add("Silu", k_unary<U::Silu>, 1, 1); add("Mish", k_unary<U::Mish>, 1, 1); add("Clip", k_unary<U::Clip>, 1, 1);
    add("IsNaN", k_isnan<false>, 1, 1); add("IsInf", k_isnan<true>, 1, 1); add("Not", k_not, 1, 1);
    add("Add", k_binary<B::Add>, 2, 2); add("Sub", k_binary<B::Sub>, 2, 2); add("Mul", k_binary<B::Mul>, 2, 2);
    add("Div", k_binary<B::Div>, 2, 2); add("Pow", k_binary<B::Pow>, 2, 2);
    add("Max", k_binary<B::Max>, 2, 2); add("Min", k_binary<B::Min>, 2, 2);
    add("Greater", k_binary<B::Gt>, 2, 2); add("Less", k_binary<B::Lt>, 2, 2); add("Equal", k_binary<B::Eq>, 2, 2);
    add("GreaterOrEqual", k_binary<B::Ge>, 2, 2); add("LessOrEqual", k_binary<B::Le>, 2, 2);
    add("And", k_binary<B::And>, 2, 2); add("Or", k_binary<B::Or>, 2, 2);
    add("Where", k_where, 3, 3); add("Cast", k_cast, 1, 1); add("Identity", k_identity, 1, 1);
    add("Gemm", k_gemm, 2, 3); add("MatMul", k_matmul, 2, 2); add("SquaredEuclidean", k_sqdist, 2, 2);
    add("Softmax", k_softmax<false>, 1, 1); add("LogSoftmax", k_softmax<true>, 1, 1);
    add("ArgMax", k_arg<true>, 1, 1); add("ArgMin", k_arg<false>, 1, 1);
    add("ReduceSum", k_reduce<R::Sum>, 1, 1); add("ReduceMean", k_reduce<R::Mean>, 1, 1);
    add("ReduceMax", k_reduce<R::Max>, 1, 1); add("ReduceMin", k_reduce<R::Min>, 1, 1);
    add("ReduceProd", k_reduce<R::Prod>, 1, 1);
    add("Reshape", k_reshape, 1, 2); add("Flatten", k_flatten, 1, 1); add("Transpose", k_transpose, 1, 1);
    add("Concat", k_concat, 1, 1 << 16); add("Unsqueeze", k_unsqueeze, 1, 1); add("Squeeze", k_squeeze, 1, 1);
    add("Gather", k_gather, 2, 2); add("Shape", k_shape, 1, 1); add("Slice", k_slice, 1, 1);
    add("TreeEnsemble", k_tree_ensemble, 6, 6, 1, validate_tree_tensors);
    return t;
}

}  // namespace

const std::map<std::string, KernelInfo>& kernel_table() {
    static const std::map<std::string, KernelInfo> t = build_table();
    return t;
}

const KernelInfo* find_kernel(const std::string& op) {
    const auto& t = kernel_table();
    auto it = t.find(op);
    return it == t.end() ? nullptr : &it->second;
}

std::vector<std::string> supported_operators() {
    std::vector<std::string> v;
    for (const auto& kv : kernel_table()) v.push_back(kv.first);
    return v;
}

}  // namespace mle
