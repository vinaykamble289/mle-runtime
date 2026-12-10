#define MLE_C_API_BUILD
#include "mle/c_api.h"

#include "mle/runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <new>

struct mle_model {
    std::shared_ptr<const mle::Model> m;
    std::string meta;
};
struct mle_session {
    std::shared_ptr<mle::Session> s;
};
struct mle_tensor {
    mle::Tensor t;
};

namespace {

char* dup(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

template <class F> mle_status guard(char** error, F&& f) {
    if (error) *error = nullptr;
    try {
        f();
        return MLE_OK;
    } catch (const mle::Error& e) {
        if (error) *error = dup(e.what());
        return static_cast<mle_status>(e.code());
    } catch (const std::bad_alloc&) {
        if (error) *error = dup("out of memory");
        return MLE_ERR_RESOURCE_LIMIT;
    } catch (const std::exception& e) {
        if (error) *error = dup(e.what());
        return MLE_ERR_INTERNAL;
    } catch (...) {
        if (error) *error = dup("unknown error");
        return MLE_ERR_INTERNAL;
    }
}

}  // namespace

extern "C" {

uint32_t mle_abi_version(void) { return MLE_C_ABI_VERSION; }
const char* mle_version_string(void) { return mle::kVersion; }
void mle_string_free(char* s) { std::free(s); }

mle_status mle_model_load(const char* path, int verify, mle_model** out, char** error) {
    return guard(error, [&] {
        if (!path || !out) throw mle::Error(mle::ErrorCode::InvalidArgument, "null argument");
        *out = nullptr;
        mle::LoadOptions o;
        o.verify_checksums = verify != 0;
        auto* h = new mle_model{mle::Model::load_file(path, o), {}};
        h->meta = h->m->metadata_json();
        *out = h;
    });
}

mle_status mle_model_load_buffer(const void* data, size_t size, int verify, mle_model** out, char** error) {
    return guard(error, [&] {
        if (!data || !out) throw mle::Error(mle::ErrorCode::InvalidArgument, "null argument");
        *out = nullptr;
        mle::LoadOptions o;
        o.verify_checksums = verify != 0;
        auto* h = new mle_model{mle::Model::load_buffer(data, size, o), {}};
        h->meta = h->m->metadata_json();
        *out = h;
    });
}

void mle_model_release(mle_model* m) { delete m; }
size_t mle_model_input_count(const mle_model* m) { return m ? m->m->inputs().size() : 0; }
size_t mle_model_output_count(const mle_model* m) { return m ? m->m->outputs().size() : 0; }
const char* mle_model_input_name(const mle_model* m, size_t i) {
    return (m && i < m->m->inputs().size()) ? m->m->inputs()[i].name.c_str() : nullptr;
}
const char* mle_model_output_name(const mle_model* m, size_t i) {
    return (m && i < m->m->outputs().size()) ? m->m->outputs()[i].name.c_str() : nullptr;
}
int mle_model_input_dtype(const mle_model* m, size_t i) {
    return (m && i < m->m->inputs().size()) ? static_cast<int>(m->m->inputs()[i].dtype) : 0;
}
const char* mle_model_metadata_json(const mle_model* m) { return m ? m->meta.c_str() : nullptr; }

mle_status mle_session_create(const mle_model* m, int threads, mle_session** out, char** error) {
    return guard(error, [&] {
        if (!m || !out) throw mle::Error(mle::ErrorCode::InvalidArgument, "null argument");
        *out = nullptr;
        mle::SessionOptions o;
        o.num_threads = threads;
        *out = new mle_session{std::make_shared<mle::Session>(m->m, o)};
    });
}
void mle_session_release(mle_session* s) { delete s; }

mle_status mle_tensor_create(mle_dtype dtype, const int64_t* shape, size_t rank, const void* data, size_t nbytes,
                             mle_tensor** out, char** error) {
    return guard(error, [&] {
        if (!out || (rank && !shape)) throw mle::Error(mle::ErrorCode::InvalidArgument, "null argument");
        *out = nullptr;
        if (!mle::dtype_valid(static_cast<uint8_t>(dtype)) || rank > 8)
            throw mle::Error(mle::ErrorCode::InvalidArgument, "invalid dtype or rank");
        std::vector<int64_t> s(shape, shape + rank);
        for (int64_t d : s)
            if (d < 0) throw mle::Error(mle::ErrorCode::InvalidArgument, "negative dimension");
        mle::Tensor t = mle::Tensor::allocate(static_cast<mle::DType>(dtype), s);
        if (t.nbytes() != nbytes) throw mle::Error(mle::ErrorCode::InvalidArgument, "nbytes does not match shape and dtype");
        if (nbytes) {
            if (!data) throw mle::Error(mle::ErrorCode::InvalidArgument, "null data");
            std::memcpy(t.mutable_ptr<uint8_t>(), data, nbytes);
        }
        *out = new mle_tensor{std::move(t)};
    });
}
void mle_tensor_release(mle_tensor* t) { delete t; }
mle_dtype mle_tensor_dtype(const mle_tensor* t) { return t ? static_cast<mle_dtype>(t->t.dtype) : static_cast<mle_dtype>(0); }
size_t mle_tensor_rank(const mle_tensor* t) { return t ? t->t.rank() : 0; }
const int64_t* mle_tensor_shape(const mle_tensor* t) { return t ? t->t.shape.data() : nullptr; }
const void* mle_tensor_data(const mle_tensor* t) { return t ? t->t.data : nullptr; }
size_t mle_tensor_nbytes(const mle_tensor* t) { return t ? t->t.nbytes() : 0; }

mle_status mle_session_run(mle_session* s, size_t n_in, const char* const* in_names, const mle_tensor* const* ins,
                           size_t n_out, const char* const* out_names, mle_tensor** outs, char** error) {
    return guard(error, [&] {
        if (!s || (n_in && (!in_names || !ins)) || (n_out && !outs))
            throw mle::Error(mle::ErrorCode::InvalidArgument, "null argument");
        for (size_t i = 0; i < n_out; ++i) outs[i] = nullptr;
        std::vector<std::pair<std::string, mle::Tensor>> feeds;
        for (size_t i = 0; i < n_in; ++i) {
            if (!in_names[i] || !ins[i]) throw mle::Error(mle::ErrorCode::InvalidArgument, "null input");
            feeds.emplace_back(in_names[i], ins[i]->t);
        }
        std::vector<std::string> names;
        if (out_names) {
            for (size_t i = 0; i < n_out; ++i) {
                if (!out_names[i]) throw mle::Error(mle::ErrorCode::InvalidArgument, "null output name");
                names.emplace_back(out_names[i]);
            }
        } else if (n_out != s->s->model().outputs().size()) {
            throw mle::Error(mle::ErrorCode::InvalidArgument, "n_outputs must equal the model output count when names are NULL");
        }
        auto res = s->s->run(feeds, names);
        for (size_t i = 0; i < n_out; ++i) outs[i] = new mle_tensor{std::move(res[i])};
    });
}

size_t mle_provider_count(void) { return 1; }
const char* mle_provider_name(size_t i) { return i == 0 ? "cpu" : nullptr; }

const char* mle_cpu_features(void) {
    static std::string s = [] {
        const auto& f = mle::cpu_features();
        std::string r = f.arch;
        if (f.sse2) r += " sse2";
        if (f.sse41) r += " sse4.1";
        if (f.avx) r += " avx";
        if (f.avx2) r += " avx2";
        if (f.fma) r += " fma";
        if (f.avx512f) r += " avx512f";
        if (f.neon) r += " neon";
        return r;
    }();
    return s.c_str();
}

}  // extern "C"
