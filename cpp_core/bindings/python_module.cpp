// pybind11 bindings: mle_runtime._core
//
// Inputs: C-contiguous NumPy arrays of the declared dtype are passed to the
// native session zero-copy (the array objects are kept alive for the duration
// of the call). Anything else is converted by the Python layer first.
// Outputs: freshly allocated session tensors are exposed to NumPy zero-copy via
// a capsule that owns a reference to the native buffer. Outputs aliasing model
// weights, user inputs or another returned output are copied.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <set>

#include "mle/runtime.hpp"

namespace py = pybind11;

namespace {

mle::DType dtype_from_numpy(const py::dtype& dt) {
    char k = dt.kind();
    auto sz = dt.itemsize();
    if (k == 'f' && sz == 4) return mle::DType::F32;
    if (k == 'f' && sz == 8) return mle::DType::F64;
    if (k == 'i' && sz == 8) return mle::DType::I64;
    if (k == 'i' && sz == 4) return mle::DType::I32;
    if (k == 'i' && sz == 2) return mle::DType::I16;
    if (k == 'i' && sz == 1) return mle::DType::I8;
    if (k == 'u' && sz == 1) return mle::DType::U8;
    if (k == 'b') return mle::DType::BOOL;
    throw mle::Error(mle::ErrorCode::InvalidArgument, "unsupported NumPy dtype " + std::string(py::str(dt)));
}

py::dtype numpy_dtype(mle::DType d) {
    switch (d) {
        case mle::DType::F32: return py::dtype("float32");
        case mle::DType::F64: return py::dtype("float64");
        case mle::DType::I64: return py::dtype("int64");
        case mle::DType::I32: return py::dtype("int32");
        case mle::DType::I16: return py::dtype("int16");
        case mle::DType::I8: return py::dtype("int8");
        case mle::DType::U8: return py::dtype("uint8");
        case mle::DType::BOOL: return py::dtype("bool");
        case mle::DType::F16: return py::dtype("float16");
        default: throw mle::Error(mle::ErrorCode::InvalidArgument, "dtype has no NumPy equivalent");
    }
}

py::array to_numpy(const mle::Tensor& t, std::set<const void*>& handed_out) {
    std::vector<py::ssize_t> shape(t.shape.begin(), t.shape.end());
    py::dtype dt = numpy_dtype(t.dtype);
    bool zero_copy = t.session_owned && t.data && !handed_out.count(t.data);
    if (!zero_copy) {
        py::array a(dt, shape);
        if (t.nbytes()) std::memcpy(a.mutable_data(), t.data, t.nbytes());
        return a;
    }
    handed_out.insert(t.data);
    auto* holder = new std::shared_ptr<const void>(t.owner);
    py::capsule cap(holder, [](void* p) { delete static_cast<std::shared_ptr<const void>*>(p); });
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t s = static_cast<py::ssize_t>(mle::dtype_size(t.dtype));
    for (size_t i = shape.size(); i-- > 0;) { strides[i] = s; s *= shape[i]; }
    return py::array(dt, shape, strides, t.data, cap);
}

py::dict value_info(const mle::ValueInfo& v) {
    py::dict d;
    d["name"] = v.name;
    d["dtype"] = mle::dtype_name(v.dtype);
    py::list shape;
    for (size_t i = 0; i < v.dims.size(); ++i) {
        if (v.dims[i] >= 0) shape.append(v.dims[i]);
        else if (!v.symbols[i].empty()) shape.append(v.symbols[i]);
        else shape.append(py::none());
    }
    d["shape"] = shape;
    return d;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "MLE Runtime native CPU provider";
    m.attr("__version__") = mle::kVersion;
    m.attr("ABI_VERSION") = mle::kAbiVersion;

    // Error codes are translated to mle_runtime.errors classes by the Python layer.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const mle::Error& e) {
            py::object exc = py::module_::import("mle_runtime._native").attr("make_error")(static_cast<int>(e.code()), e.what());
            PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exc.ptr())), exc.ptr());
        }
    });

    m.def("cpu_features", [] {
        const auto& f = mle::cpu_features();
        py::dict d;
        d["arch"] = f.arch;
        d["sse2"] = f.sse2; d["sse4_1"] = f.sse41; d["avx"] = f.avx; d["avx2"] = f.avx2;
        d["fma"] = f.fma; d["avx512f"] = f.avx512f; d["neon"] = f.neon;
        return d;
    });
    m.def("supported_operators", &mle::supported_operators);
    m.def("crc32", [](py::bytes b) {
        std::string s = b;
        return mle::crc32(s.data(), s.size());
    });

    py::class_<mle::Model, std::shared_ptr<mle::Model>>(m, "Model")
        .def_static("load", [](const std::string& path, bool verify) {
            mle::LoadOptions o;
            o.verify_checksums = verify;
            std::shared_ptr<const mle::Model> r;
            {
                py::gil_scoped_release rel;
                r = mle::Model::load_file(path, o);
            }
            return std::const_pointer_cast<mle::Model>(r);
        }, py::arg("path"), py::arg("verify_checksums") = true)
        .def_static("from_bytes", [](py::bytes data, bool verify) {
            mle::LoadOptions o;
            o.verify_checksums = verify;
            std::string s = data;
            std::shared_ptr<const mle::Model> r;
            {
                py::gil_scoped_release rel;
                r = mle::Model::load_buffer(s.data(), s.size(), o);
            }
            return std::const_pointer_cast<mle::Model>(r);
        }, py::arg("data"), py::arg("verify_checksums") = true)
        .def_property_readonly("inputs", [](const mle::Model& mm) {
            py::list l;
            for (const auto& v : mm.inputs()) l.append(value_info(v));
            return l;
        })
        .def_property_readonly("outputs", [](const mle::Model& mm) {
            py::list l;
            for (const auto& v : mm.outputs()) l.append(value_info(v));
            return l;
        })
        .def_property_readonly("metadata_json", [](const mle::Model& mm) { return py::bytes(mm.metadata_json()); })
        .def_property_readonly("memory_mapped", &mle::Model::memory_mapped)
        .def_property_readonly("checksums_verified", &mle::Model::checksums_verified)
        .def_property_readonly("file_size", &mle::Model::file_size)
        .def_property_readonly("format_version", [](const mle::Model& mm) {
            return std::to_string(mm.format_major()) + "." + std::to_string(mm.format_minor());
        })
        .def_property_readonly("num_nodes", [](const mle::Model& mm) { return mm.nodes().size(); })
        .def_property_readonly("op_types", [](const mle::Model& mm) {
            std::set<std::string> s;
            for (const auto& n : mm.nodes()) s.insert(n.op_type);
            return std::vector<std::string>(s.begin(), s.end());
        });

    py::class_<mle::Session>(m, "Session")
        .def(py::init([](std::shared_ptr<mle::Model> model, int threads, size_t mem_limit, bool force_scalar, bool profile) {
                 mle::SessionOptions o;
                 o.num_threads = threads;
                 o.memory_limit_bytes = mem_limit;
                 o.force_scalar = force_scalar;
                 o.profile = profile;
                 return new mle::Session(model, o);
             }),
             py::arg("model"), py::arg("num_threads") = 0, py::arg("memory_limit_bytes") = 0,
             py::arg("force_scalar") = false, py::arg("profile") = false, py::keep_alive<1, 2>())
        .def_property_readonly("num_threads", &mle::Session::num_threads)
        .def_property_readonly("kernel_isa", &mle::Session::kernel_isa)
        .def("run", [](const mle::Session& s, py::dict feeds, py::object outputs) {
            std::vector<std::pair<std::string, mle::Tensor>> f;
            std::vector<py::array> keep;
            for (auto item : feeds) {
                std::string name = py::cast<std::string>(item.first);
                py::array a = py::reinterpret_borrow<py::array>(item.second);
                if (!(a.flags() & py::array::c_style))
                    throw mle::Error(mle::ErrorCode::InvalidArgument, "input '" + name + "' must be C-contiguous");
                char bo = a.dtype().byteorder();
                const uint16_t probe = 1;
                const char native_bo = *reinterpret_cast<const char*>(&probe) ? '<' : '>';
                if (!(bo == '=' || bo == '|' || bo == native_bo))
                    throw mle::Error(mle::ErrorCode::InvalidArgument, "input '" + name + "' must use native byte order");
                std::vector<int64_t> shape(a.shape(), a.shape() + a.ndim());
                f.emplace_back(name, mle::Tensor::borrow(dtype_from_numpy(a.dtype()), shape, a.data()));
                keep.push_back(a);
            }
            std::vector<std::string> names;
            if (!outputs.is_none()) names = py::cast<std::vector<std::string>>(outputs);
            std::vector<mle::Tensor> res;
            mle::RunStats stats;
            {
                py::gil_scoped_release rel;
                res = s.run(f, names, &stats);
            }
            std::set<const void*> handed;
            py::list out;
            for (const auto& t : res) out.append(to_numpy(t, handed));
            py::list prof;
            for (const auto& n : stats.nodes) prof.append(py::make_tuple(n.op_type, n.name, n.micros));
            return py::make_tuple(out, stats.peak_bytes, prof);
        }, py::arg("feeds"), py::arg("outputs") = py::none());
}
