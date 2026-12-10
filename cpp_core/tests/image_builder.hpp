// Minimal in-memory MLE v3 image builder for native tests and fuzzing.
// (Production artifacts are written by mle_runtime/format/writer.py.)
#pragma once

#include "mle/runtime.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace mletest {

struct Buf {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) { for (int i = 0; i < 2; ++i) b.push_back(uint8_t(v >> (8 * i))); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i))); }
    void f64(double d) { uint64_t v; std::memcpy(&v, &d, 8); u64(v); }
    void str(const std::string& s) { u32(uint32_t(s.size())); b.insert(b.end(), s.begin(), s.end()); }
    void raw(const void* p, size_t n) { auto c = static_cast<const uint8_t*>(p); b.insert(b.end(), c, c + n); }
    void pad_to(size_t align) { while (b.size() % align) b.push_back(0); }
};

struct TensorSpec {
    std::string name;
    mle::DType dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

struct AttrSpec {
    std::string name;
    uint8_t type;  // 1 int, 2 float, 4 ints, 5 floats
    int64_t i = 0;
    double f = 0;
    std::vector<int64_t> ints;
    std::vector<double> floats;
};

struct NodeSpec {
    std::string op;
    std::vector<std::string> in, out;
    std::vector<AttrSpec> attrs;
};

struct IoSpec {
    std::string name;
    mle::DType dtype;
    std::vector<int64_t> dims;
};

inline void write_io(Buf& g, const IoSpec& v) {
    g.str(v.name);
    g.u8(uint8_t(v.dtype));
    g.u8(uint8_t(v.dims.size()));
    for (int64_t d : v.dims) g.u64(uint64_t(d));
    for (size_t i = 0; i < v.dims.size(); ++i) g.str("");
}

inline std::vector<uint8_t> build_image(const std::vector<IoSpec>& inputs, const std::vector<IoSpec>& outputs,
                                        const std::vector<NodeSpec>& nodes, const std::vector<TensorSpec>& tensors,
                                        const std::string& meta = "{}") {
    Buf g;
    g.u32(1);
    g.str("mle");
    g.u32(1);
    g.u32(uint32_t(inputs.size()));
    for (auto& v : inputs) write_io(g, v);
    g.u32(uint32_t(outputs.size()));
    for (auto& v : outputs) write_io(g, v);
    g.u32(uint32_t(nodes.size()));
    for (auto& n : nodes) {
        g.str(n.op);
        g.str(n.op + "_node");
        g.u32(uint32_t(n.in.size()));
        for (auto& s : n.in) g.str(s);
        g.u32(uint32_t(n.out.size()));
        for (auto& s : n.out) g.str(s);
        g.u32(uint32_t(n.attrs.size()));
        for (auto& a : n.attrs) {
            g.str(a.name);
            g.u8(a.type);
            if (a.type == 1) g.u64(uint64_t(a.i));
            else if (a.type == 2) g.f64(a.f);
            else if (a.type == 4) { g.u32(uint32_t(a.ints.size())); for (auto v : a.ints) g.u64(uint64_t(v)); }
            else if (a.type == 5) { g.u32(uint32_t(a.floats.size())); for (auto v : a.floats) g.f64(v); }
        }
    }
    Buf idx, data;
    idx.u32(uint32_t(tensors.size()));
    for (auto& t : tensors) {
        data.pad_to(64);
        idx.str(t.name);
        idx.u8(uint8_t(t.dtype));
        idx.u8(uint8_t(t.shape.size()));
        idx.u16(0);
        for (auto d : t.shape) idx.u64(uint64_t(d));
        idx.u64(data.b.size());
        idx.u64(t.bytes.size());
        data.raw(t.bytes.data(), t.bytes.size());
    }
    Buf meta_b;
    meta_b.raw(meta.data(), meta.size());
    std::vector<std::pair<uint32_t, std::pair<std::vector<uint8_t>*, uint32_t>>> secs = {
        {1, {&meta_b.b, 8}}, {2, {&g.b, 8}}, {3, {&idx.b, 8}}, {4, {&data.b, 64}}};
    Buf f;
    f.b.resize(64 + secs.size() * 48, 0);
    struct Ent { uint32_t kind, align; uint64_t off, len; uint32_t crc; };
    std::vector<Ent> ents;
    for (auto& s : secs) {
        f.pad_to(s.second.second);
        Ent e{s.first, s.second.second, f.b.size(), s.second.first->size(),
              mle::crc32(s.second.first->data(), s.second.first->size())};
        f.raw(s.second.first->data(), s.second.first->size());
        ents.push_back(e);
    }
    Buf table;
    for (auto& e : ents) {
        table.u32(e.kind); table.u32(0); table.u64(e.off); table.u64(e.len); table.u64(e.len);
        table.u32(e.crc); table.u32(e.align); table.u64(0);
    }
    Buf hdr;
    const uint8_t magic[8] = {0x89, 'M', 'L', 'E', '\r', '\n', 0x1A, '\n'};
    hdr.raw(magic, 8);
    hdr.u16(3); hdr.u16(0); hdr.u32(64); hdr.u32(0); hdr.u32(uint32_t(ents.size()));
    hdr.u64(64); hdr.u64(f.b.size()); hdr.u32(0x01020304u); hdr.u32(0); hdr.u32(0);
    hdr.u32(mle::crc32(table.b.data(), table.b.size())); hdr.u32(0); hdr.u32(0);
    uint32_t hc = mle::crc32(hdr.b.data(), 64);
    std::memcpy(hdr.b.data() + 56, &hc, 4);  // little-endian hosts (tests only)
    std::memcpy(f.b.data(), hdr.b.data(), 64);
    std::memcpy(f.b.data() + 64, table.b.data(), table.b.size());
    return f.b;
}

template <class T> TensorSpec tensor(const std::string& name, mle::DType dt, std::vector<int64_t> shape, std::vector<T> vals) {
    TensorSpec t{name, dt, std::move(shape), {}};
    t.bytes.resize(vals.size() * sizeof(T));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

}  // namespace mletest
