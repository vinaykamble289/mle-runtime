// Fuzz target for the model loader and session planner.
//
//  * With libFuzzer: build with -fsanitize=fuzzer,address and do not define
//    MLE_FUZZ_STANDALONE; LLVMFuzzerTestOneInput is the entry point.
//  * Standalone (CTest smoke run, any compiler): deterministic random mutations
//    of a valid seed image; every input must be either accepted or rejected
//    with mle::Error — never crash, hang or throw anything else.
#include "image_builder.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

static int run_one(const uint8_t* data, size_t size) {
    if (size == 0) return 0;
    try {
        mle::LoadOptions o;
        auto m = mle::Model::load_buffer(data, size, o);
        mle::SessionOptions so;
        so.num_threads = 1;
        so.memory_limit_bytes = 64u << 20;
        mle::Session s(m, so);
        // Try one inference with a small input if the first input is float64 rank 2.
        if (!m->inputs().empty() && m->inputs()[0].dtype == mle::DType::F64 && m->inputs()[0].dims.size() == 2) {
            int64_t f = m->inputs()[0].dims[1] >= 0 && m->inputs()[0].dims[1] < 64 ? m->inputs()[0].dims[1] : 3;
            std::vector<double> x(size_t(2 * f), 0.25);
            s.run({{m->inputs()[0].name, mle::Tensor::borrow(mle::DType::F64, {2, f}, x.data())}});
        }
    } catch (const mle::Error&) {
    }
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) { return run_one(data, size); }

#ifdef MLE_FUZZ_STANDALONE
using namespace mletest;
int main(int argc, char** argv) {
    long iters = argc > 1 ? std::atol(argv[1]) : 10000;
    std::vector<int32_t> nodes = {0, 1, 2, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 1};
    std::vector<double> thr = {0.5, 0, 0}, leaf = {1.0, 2.0}, tw = {1.0};
    std::vector<int32_t> trees = {0, 0, 1};
    std::vector<std::vector<uint8_t>> seeds = {
        build_image({{"X", mle::DType::F64, {-1, 3}}}, {{"P", mle::DType::F64, {-1, 2}}},
                    {{"Gemm", {"X", "W"}, {"Z"}, {}}, {"Softmax", {"Z"}, {"P"}, {}}},
                    {tensor("W", mle::DType::F64, {3, 2}, std::vector<double>{1, 2, 3, 4, 5, 6})}),
        build_image({{"X", mle::DType::F64, {-1, 2}}}, {{"Y", mle::DType::F64, {-1, 1}}},
                    {{"TreeEnsemble", {"X", "n", "t", "l", "tr", "w"}, {"Y"}, {{"n_targets", 1, 1}}}},
                    {tensor("n", mle::DType::I32, {3, 5}, nodes), tensor("t", mle::DType::F64, {3}, thr),
                     tensor("l", mle::DType::F64, {2}, leaf), tensor("tr", mle::DType::I32, {1, 3}, trees),
                     tensor("w", mle::DType::F64, {1}, tw)})};
    std::mt19937_64 rng(12345);
    long accepted = 0;
    for (long i = 0; i < iters; ++i) {
        auto img = seeds[size_t(i) % seeds.size()];
        int muts = 1 + int(rng() % 8);
        for (int k = 0; k < muts; ++k) {
            size_t pos = rng() % img.size();
            switch (rng() % 4) {
                case 0: img[pos] ^= uint8_t(1u << (rng() % 8)); break;
                case 1: img[pos] = uint8_t(rng()); break;
                case 2: img.resize(pos + 1); break;
                default: img[pos] = (rng() % 2) ? 0xFF : 0x00; break;
            }
            if (img.empty()) img.push_back(0);
        }
        // Re-seal checksums half of the time so structural parsing is reached.
        if (rng() % 2 && img.size() >= 64) {
            // recompute section CRCs and header CRC on a best-effort basis
            uint32_t nsec;
            std::memcpy(&nsec, img.data() + 20, 4);
            if (nsec <= 64 && 64 + uint64_t(nsec) * 48 <= img.size()) {
                for (uint32_t s = 0; s < nsec; ++s) {
                    uint8_t* e = img.data() + 64 + s * 48;
                    uint64_t off, len;
                    std::memcpy(&off, e + 8, 8);
                    std::memcpy(&len, e + 16, 8);
                    if (off <= img.size() && len <= img.size() - off) {
                        uint32_t c = mle::crc32(img.data() + off, size_t(len));
                        std::memcpy(e + 32, &c, 4);
                    }
                }
            }
            uint64_t fsz = img.size();
            std::memcpy(img.data() + 32, &fsz, 8);
            std::memset(img.data() + 56, 0, 4);
            uint32_t hc = mle::crc32(img.data(), 64);
            std::memcpy(img.data() + 56, &hc, 4);
        }
        try {
            auto m = mle::Model::load_buffer(img.data(), img.size());
            (void)m;
            ++accepted;
        } catch (const mle::Error&) {
        }
        run_one(img.data(), img.size());
    }
    std::printf("fuzz smoke: %ld iterations, %ld images parsed, no crashes\n", iters, accepted);
    return 0;
}
#endif
