// Native unit tests (no external framework; registered with CTest).
// Pass --force-scalar to exercise the non-SIMD kernel path.
#include "image_builder.hpp"
#include "internal.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>

using namespace mle;
using namespace mletest;

static int g_fail = 0, g_pass = 0;
static bool g_scalar = false;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (cond) ++g_pass;                                                            \
        else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

template <class F> static ErrorCode expect_error(F&& f) {
    try {
        f();
    } catch (const Error& e) {
        return e.code();
    } catch (...) {
        return ErrorCode::Internal;
    }
    return ErrorCode::Ok;
}

static SessionOptions opts(int threads = 2) {
    SessionOptions o;
    o.num_threads = threads;
    o.force_scalar = g_scalar;
    return o;
}

static std::vector<uint8_t> gemm_softmax_image() {
    // probs = softmax(X @ W + b), X: [N, 3]
    std::vector<double> W = {1, 2, 3, 4, 5, 6}, b = {0.5, -0.5};
    return build_image({{"X", DType::F64, {-1, 3}}}, {{"probs", DType::F64, {-1, 2}}},
                       {{"Gemm", {"X", "W", "b"}, {"z"}, {}}, {"Softmax", {"z"}, {"probs"}, {{"axis", 1, -1}}}},
                       {tensor("W", DType::F64, {3, 2}, W), tensor("b", DType::F64, {2}, b)});
}

static void test_gemm_softmax() {
    auto img = gemm_softmax_image();
    auto m = Model::load_buffer(img.data(), img.size());
    CHECK(m->checksums_verified());
    CHECK(m->inputs().size() == 1 && m->outputs()[0].name == "probs");
    Session s(m, opts());
    std::vector<double> x = {1, 0, 0, 0, 1, 0, 0.5, 0.5, 2.0};
    auto out = s.run({{"X", Tensor::borrow(DType::F64, {3, 3}, x.data())}});
    CHECK(out.size() == 1 && out[0].shape == std::vector<int64_t>({3, 2}));
    const double* p = out[0].ptr<double>();
    for (int i = 0; i < 3; ++i) {
        double z0 = x[i * 3] * 1 + x[i * 3 + 1] * 3 + x[i * 3 + 2] * 5 + 0.5;
        double z1 = x[i * 3] * 2 + x[i * 3 + 1] * 4 + x[i * 3 + 2] * 6 - 0.5;
        double m0 = std::max(z0, z1), e0 = std::exp(z0 - m0), e1 = std::exp(z1 - m0);
        CHECK(std::fabs(p[i * 2] - e0 / (e0 + e1)) < 1e-12);
        CHECK(std::fabs(p[i * 2] + p[i * 2 + 1] - 1.0) < 1e-12);
    }
    // wrong dtype / rank / unknown input are rejected
    std::vector<float> xf(9, 0.f);
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F32, {3, 3}, xf.data())}}); }) == ErrorCode::InvalidArgument);
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F64, {9}, x.data())}}); }) == ErrorCode::InvalidArgument);
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F64, {3, 2}, x.data())}}); }) == ErrorCode::InvalidArgument);
    CHECK(expect_error([&] { s.run({}); }) == ErrorCode::InvalidArgument);
}

static void test_simd_matches_scalar() {
    // Gemm with K and N not multiples of the SIMD width.
    const int M = 37, K = 29, N = 11;
    std::vector<double> W(K * N), X(M * K);
    for (int i = 0; i < K * N; ++i) W[size_t(i)] = std::sin(i * 0.37);
    for (int i = 0; i < M * K; ++i) X[size_t(i)] = std::cos(i * 0.11);
    auto img = build_image({{"X", DType::F64, {-1, K}}}, {{"Y", DType::F64, {-1, N}}},
                           {{"Gemm", {"X", "W"}, {"Y"}, {}}}, {tensor("W", DType::F64, {K, N}, W)});
    auto m = Model::load_buffer(img.data(), img.size());
    SessionOptions a = opts(), b = opts();
    a.force_scalar = true;
    b.force_scalar = false;
    Session sa(m, a), sb(m, b);
    auto ya = sa.run({{"X", Tensor::borrow(DType::F64, {M, K}, X.data())}});
    auto yb = sb.run({{"X", Tensor::borrow(DType::F64, {M, K}, X.data())}});
    double maxd = 0;
    for (int i = 0; i < M * N; ++i) {
        double ref = 0;
        for (int k = 0; k < K; ++k) ref += X[size_t((i / N) * K + k)] * W[size_t(k * N + i % N)];
        maxd = std::max(maxd, std::fabs(ya[0].ptr<double>()[i] - ref));
        maxd = std::max(maxd, std::fabs(yb[0].ptr<double>()[i] - ref));
    }
    CHECK(maxd < 1e-12);
    std::printf("  simd isa=%s scalar isa=%s max|diff|=%.3g\n", sb.kernel_isa(), sa.kernel_isa(), maxd);
}

static void test_tree_ensemble() {
    // One stump: x0 <= 0.5 -> 1.0 else 2.0; NaN goes left (flag 4).
    std::vector<int32_t> nodes = {0, 1, 2, 1 | 4, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 1};
    std::vector<double> thr = {0.5, 0, 0}, leaf = {1.0, 2.0}, tw = {1.0};
    std::vector<int32_t> trees = {0, 0, 1};
    auto img = build_image({{"X", DType::F64, {-1, 2}}}, {{"Y", DType::F64, {-1, 1}}},
                           {{"TreeEnsemble", {"X", "n", "t", "l", "tr", "w"}, {"Y"}, {{"n_targets", 1, 1}, {"base_values", 5, 0, 0, {}, {10.0}}}}},
                           {tensor("n", DType::I32, {3, 5}, nodes), tensor("t", DType::F64, {3}, thr),
                            tensor("l", DType::F64, {2}, leaf), tensor("tr", DType::I32, {1, 3}, trees),
                            tensor("w", DType::F64, {1}, tw)});
    auto m = Model::load_buffer(img.data(), img.size());
    Session s(m, opts());
    std::vector<double> x = {0.5, 0, 0.6, 0, NAN, 0};
    auto y = s.run({{"X", Tensor::borrow(DType::F64, {3, 2}, x.data())}});
    CHECK(y[0].ptr<double>()[0] == 11.0);
    CHECK(y[0].ptr<double>()[1] == 12.0);
    CHECK(y[0].ptr<double>()[2] == 11.0);
    std::vector<double> x1 = {0.1};
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F64, {1, 1}, x1.data())}}); }) == ErrorCode::InvalidArgument);

    // A child index pointing backwards (potential infinite loop) must be rejected at session creation.
    std::vector<int32_t> bad = {0, 0, 2, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 1};
    auto img2 = build_image({{"X", DType::F64, {-1, 2}}}, {{"Y", DType::F64, {-1, 1}}},
                            {{"TreeEnsemble", {"X", "n", "t", "l", "tr", "w"}, {"Y"}, {{"n_targets", 1, 1}}}},
                            {tensor("n", DType::I32, {3, 5}, bad), tensor("t", DType::F64, {3}, thr),
                             tensor("l", DType::F64, {2}, leaf), tensor("tr", DType::I32, {1, 3}, trees),
                             tensor("w", DType::F64, {1}, tw)});
    auto m2 = Model::load_buffer(img2.data(), img2.size());
    CHECK(expect_error([&] { Session s2(m2, opts()); }) == ErrorCode::Graph);
}

static void test_graph_validation() {
    // cycle: a = Relu(b), b = Relu(a)
    auto img = build_image({{"X", DType::F32, {2}}}, {{"a", DType::F32, {2}}},
                           {{"Relu", {"b"}, {"a"}, {}}, {"Relu", {"a"}, {"b"}, {}}}, {});
    auto m = Model::load_buffer(img.data(), img.size());
    CHECK(expect_error([&] { Session s(m, opts()); }) == ErrorCode::Graph);
    auto img2 = build_image({{"X", DType::F32, {2}}}, {{"Y", DType::F32, {2}}}, {{"NoSuchOp", {"X"}, {"Y"}, {}}}, {});
    auto m2 = Model::load_buffer(img2.data(), img2.size());
    CHECK(expect_error([&] { Session s(m2, opts()); }) == ErrorCode::UnsupportedOperator);
    auto img3 = build_image({{"X", DType::F32, {2}}}, {{"Y", DType::F32, {2}}}, {{"Relu", {"missing"}, {"Y"}, {}}}, {});
    auto m3 = Model::load_buffer(img3.data(), img3.size());
    CHECK(expect_error([&] { Session s(m3, opts()); }) == ErrorCode::Graph);
}

static void test_corruption() {
    auto img = gemm_softmax_image();
    // Truncation at every length must be rejected (never crash).
    int rejected = 0;
    for (size_t n = 0; n < img.size(); ++n) {
        if (expect_error([&] { Model::load_buffer(img.data(), n == 0 ? 1 : n); }) != ErrorCode::Ok) ++rejected;
    }
    CHECK(rejected == int(img.size()));
    // Any single flipped byte must be detected (header CRC or section CRC or structure).
    int detected = 0;
    for (size_t i = 0; i < img.size(); ++i) {
        auto c = img;
        c[i] ^= 0x5A;
        if (expect_error([&] { Session s(Model::load_buffer(c.data(), c.size()), opts()); }) != ErrorCode::Ok) ++detected;
    }
    std::printf("  single-byte corruptions detected: %d/%zu\n", detected, img.size());
    // Padding must be zero, so every byte of the file is covered.
    CHECK(detected == int(img.size()));
    // Legacy magic
    uint8_t legacy[64] = {'M', 'L', 'E', 0, 2, 0, 0, 0};
    CHECK(expect_error([&] { Model::load_buffer(legacy, sizeof legacy); }) == ErrorCode::UnsupportedVersion);
}

static void test_concurrency() {
    auto img = gemm_softmax_image();
    auto m = Model::load_buffer(img.data(), img.size());
    Session s(m, opts(4));
    std::vector<double> x(3000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i));
    auto ref = s.run({{"X", Tensor::borrow(DType::F64, {1000, 3}, x.data())}});
    std::vector<std::thread> th;
    std::vector<int> ok(8, 0);
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&, t] {
            for (int r = 0; r < 20; ++r) {
                auto y = s.run({{"X", Tensor::borrow(DType::F64, {1000, 3}, x.data())}});
                if (std::memcmp(y[0].data, ref[0].data, ref[0].nbytes()) != 0) return;
            }
            ok[size_t(t)] = 1;
        });
    for (auto& t : th) t.join();
    int all = 0;
    for (int v : ok) all += v;
    CHECK(all == 8);
    // Thread count must not change results (deterministic partitioning).
    Session s1(m, opts(1));
    auto y1 = s1.run({{"X", Tensor::borrow(DType::F64, {1000, 3}, x.data())}});
    CHECK(std::memcmp(y1[0].data, ref[0].data, ref[0].nbytes()) == 0);
}

static void test_memory_limit() {
    auto img = gemm_softmax_image();
    auto m = Model::load_buffer(img.data(), img.size());
    SessionOptions o = opts();
    o.memory_limit_bytes = 1024;
    Session s(m, o);
    std::vector<double> x(3 * 1000, 1.0);
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F64, {1000, 3}, x.data())}}); }) == ErrorCode::ResourceLimit);
    std::vector<double> small(3, 1.0);
    CHECK(expect_error([&] { s.run({{"X", Tensor::borrow(DType::F64, {1, 3}, small.data())}}); }) == ErrorCode::Ok);
}

// Regression: back-to-back parallel_for calls with many threads. A worker waking late
// for a finished generation used to take chunks of the next one with a stale job pointer.
static void test_thread_pool_generations() {
    for (int threads : {2, 12, 32}) {
        ThreadPool pool(threads);
        std::vector<int64_t> hits(64);
        for (int it = 0; it < 20000; ++it) {
            std::fill(hits.begin(), hits.end(), 0);
            pool.parallel_for(int64_t(hits.size()), 1, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) ++hits[size_t(i)];
            });
            for (int64_t h : hits)
                if (h != 1) { CHECK(h == 1); return; }
        }
        CHECK(true);
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--force-scalar") == 0) g_scalar = true;
    const auto& f = cpu_features();
    std::printf("arch=%s avx2=%d fma=%d avx512f=%d scalar=%d\n", f.arch.c_str(), f.avx2, f.fma, f.avx512f, g_scalar);
    std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"gemm_softmax", test_gemm_softmax}, {"simd_matches_scalar", test_simd_matches_scalar},
        {"tree_ensemble", test_tree_ensemble}, {"graph_validation", test_graph_validation},
        {"corruption", test_corruption}, {"concurrency", test_concurrency}, {"memory_limit", test_memory_limit},
        {"thread_pool_generations", test_thread_pool_generations}};
    for (auto& t : tests) {
        std::printf("[ RUN ] %s\n", t.first);
        try {
            t.second();
        } catch (const std::exception& e) {
            ++g_fail;
            std::printf("FAIL %s threw: %s\n", t.first, e.what());
        }
    }
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
