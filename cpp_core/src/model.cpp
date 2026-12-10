// MLE format v3 reader (see docs/specifications/mle-format-v3.md).
//
// Every integer read from the file is treated as untrusted: offsets and lengths
// are validated with overflow-checked arithmetic before any pointer is formed.
#include "mle/runtime.hpp"
#include "internal.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <set>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mle {

namespace {

constexpr uint8_t kMagic[8] = {0x89, 'M', 'L', 'E', '\r', '\n', 0x1A, '\n'};
constexpr uint8_t kLegacyMagic[4] = {'M', 'L', 'E', 0};
constexpr size_t kHeaderSize = 64;
constexpr size_t kEntrySize = 48;
constexpr uint32_t kBom = 0x01020304u;
constexpr uint32_t kKnownRequired = 1u;  // compressed sections
constexpr uint32_t kTensorAlign = 64;

enum : uint32_t { SEC_META = 1, SEC_GRAPH = 2, SEC_INDEX = 3, SEC_DATA = 4, SEC_INTEGRITY = 5, SEC_SIGNATURE = 6 };

// Little-endian loads that are independent of host alignment and byte order.
inline uint16_t ld16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline uint32_t ld32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline uint64_t ld64(const uint8_t* p) { return uint64_t(ld32(p)) | uint64_t(ld32(p + 4)) << 32; }

// ---------------------------------------------------------- memory mapping
struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
#else
    int fd = -1;
#endif
    ~MappedFile() {
#ifdef _WIN32
        if (data) UnmapViewOfFile(data);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (data) munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) close(fd);
#endif
    }
};

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) fail(ErrorCode::InvalidArgument, "path is not valid UTF-8");
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), &w[0], n);
    // Long-path support for absolute drive paths.
    if (w.size() >= 240 && w.size() > 2 && w[1] == L':' && w.compare(0, 4, L"\\\\?\\") != 0) {
        for (auto& ch : w) if (ch == L'/') ch = L'\\';
        w = L"\\\\?\\" + w;
    }
    return w;
}
#endif

std::shared_ptr<MappedFile> map_file(const std::string& path) {
    auto m = std::make_shared<MappedFile>();
#ifdef _WIN32
    std::wstring w = utf8_to_wide(path);
    m->file = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m->file == INVALID_HANDLE_VALUE)
        fail(ErrorCode::Io, "cannot open '" + path + "' (Windows error " + std::to_string(GetLastError()) + ")");
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(m->file, &sz)) fail(ErrorCode::Io, "cannot stat '" + path + "'");
    if (sz.QuadPart <= 0) fail(ErrorCode::Format, "file is empty");
    if (static_cast<unsigned long long>(sz.QuadPart) > static_cast<unsigned long long>(SIZE_MAX))
        fail(ErrorCode::ResourceLimit, "file too large to map");
    m->size = static_cast<size_t>(sz.QuadPart);
    m->mapping = CreateFileMappingW(m->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m->mapping) fail(ErrorCode::Io, "cannot create file mapping for '" + path + "'");
    m->data = static_cast<const uint8_t*>(MapViewOfFile(m->mapping, FILE_MAP_READ, 0, 0, 0));
    if (!m->data) fail(ErrorCode::Io, "cannot map '" + path + "'");
#else
    m->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (m->fd < 0) fail(ErrorCode::Io, "cannot open '" + path + "': " + std::strerror(errno));
    struct stat st;
    if (fstat(m->fd, &st) != 0) fail(ErrorCode::Io, "cannot stat '" + path + "'");
    if (!S_ISREG(st.st_mode)) fail(ErrorCode::Io, "'" + path + "' is not a regular file");
    if (st.st_size <= 0) fail(ErrorCode::Format, "file is empty");
    m->size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (p == MAP_FAILED) fail(ErrorCode::Io, "cannot mmap '" + path + "': " + std::strerror(errno));
    m->data = static_cast<const uint8_t*>(p);
#endif
    return m;
}

// --------------------------------------------------------------- cursor
class Cursor {
public:
    Cursor(const uint8_t* p, size_t n, const LoadOptions& o, const char* what) : p_(p), n_(n), o_(o), what_(what) {}
    void need(uint64_t k) const {
        if (k > n_ - pos_)
            fail(ErrorCode::Format, std::string(what_) + ": truncated at offset " + std::to_string(pos_));
    }
    uint8_t u8() { need(1); return p_[pos_++]; }
    uint16_t u16() { need(2); uint16_t v = ld16(p_ + pos_); pos_ += 2; return v; }
    uint32_t u32() { need(4); uint32_t v = ld32(p_ + pos_); pos_ += 4; return v; }
    uint64_t u64() { need(8); uint64_t v = ld64(p_ + pos_); pos_ += 8; return v; }
    int64_t i64() { return static_cast<int64_t>(u64()); }
    double f64() { uint64_t b = u64(); double d; std::memcpy(&d, &b, 8); return d; }
    std::string str() {
        uint32_t n = u32();
        if (n > o_.max_string) fail(ErrorCode::Format, std::string(what_) + ": string longer than limit");
        need(n);
        std::string s(reinterpret_cast<const char*>(p_ + pos_), n);
        pos_ += n;
        return s;
    }
    uint32_t count(uint64_t limit, uint64_t min_item_bytes, const char* item) {
        uint32_t c = u32();
        if (c > limit) fail(ErrorCode::Format, std::string(what_) + ": too many " + item);
        if (static_cast<uint64_t>(c) * min_item_bytes > n_ - pos_)
            fail(ErrorCode::Format, std::string(what_) + ": " + item + " count exceeds remaining data");
        return c;
    }
    void done() const {
        if (pos_ != n_) fail(ErrorCode::Format, std::string(what_) + ": trailing bytes");
    }

private:
    const uint8_t* p_;
    size_t n_;
    size_t pos_ = 0;
    const LoadOptions& o_;
    const char* what_;
};

ValueInfo read_value_info(Cursor& c, const LoadOptions& o) {
    ValueInfo v;
    v.name = c.str();
    uint8_t dt = c.u8(), rank = c.u8();
    if (!dtype_valid(dt)) fail(ErrorCode::Format, "graph: value '" + v.name + "' has invalid dtype");
    if (rank > o.max_rank) fail(ErrorCode::Format, "graph: value '" + v.name + "' rank exceeds limit");
    v.dtype = static_cast<DType>(dt);
    for (int i = 0; i < rank; ++i) {
        int64_t d = c.i64();
        if (d < -1) fail(ErrorCode::Format, "graph: invalid dimension");
        v.dims.push_back(d);
    }
    for (int i = 0; i < rank; ++i) v.symbols.push_back(c.str());
    return v;
}

}  // namespace

std::shared_ptr<const Model> Model::load_file(const std::string& path, const LoadOptions& opts) {
    auto mf = map_file(path);
    std::shared_ptr<Model> m(new Model());
    m->storage_ = std::shared_ptr<const void>(mf, mf->data);
    m->mapped_ = true;
    m->parse(mf->data, mf->size, opts);
    return m;
}

std::shared_ptr<const Model> Model::load_buffer(const void* data, size_t size, const LoadOptions& opts) {
    if (!data || size == 0) fail(ErrorCode::InvalidArgument, "empty buffer");
    Tensor owned = Tensor::allocate(DType::U8, {static_cast<int64_t>(size)});
    std::memcpy(owned.mutable_ptr<uint8_t>(), data, size);
    std::shared_ptr<Model> m(new Model());
    m->storage_ = owned.owner;
    m->parse(owned.ptr<uint8_t>(), size, opts);
    return m;
}

void Model::parse(const uint8_t* base, size_t size, const LoadOptions& o) {
    size_ = size;
    if (size >= 4 && std::memcmp(base, kLegacyMagic, 4) == 0)
        fail(ErrorCode::UnsupportedVersion,
             "legacy MLE 1.x/2.x artifact; convert it with `mle migrate` (2.x files embed pickle and are never loaded natively)");
    if (size < kHeaderSize) fail(ErrorCode::Format, "file too small to be an MLE artifact");
    if (std::memcmp(base, kMagic, 8) != 0) fail(ErrorCode::Format, "bad magic number: not an MLE artifact");
    major_ = ld16(base + 8);
    minor_ = ld16(base + 10);
    uint32_t hsize = ld32(base + 12), flags = ld32(base + 16), nsec = ld32(base + 20);
    uint64_t toff = ld64(base + 24), fsize = ld64(base + 32);
    uint32_t bom = ld32(base + 40), req = ld32(base + 44), opt = ld32(base + 48);
    uint32_t table_crc = ld32(base + 52), hcrc = ld32(base + 56), hres = ld32(base + 60);
    if (bom != kBom) fail(ErrorCode::Format, "invalid byte-order mark");
    if (major_ != 3) fail(ErrorCode::UnsupportedVersion, "unsupported format major version " + std::to_string(major_));
    {
        uint8_t h[kHeaderSize];
        std::memcpy(h, base, kHeaderSize);
        std::memset(h + 56, 0, 4);
        if (crc32(h, kHeaderSize) != hcrc) fail(ErrorCode::Integrity, "header checksum mismatch");
    }
    if (hsize != kHeaderSize) fail(ErrorCode::Format, "invalid header size");
    if (flags != 0) fail(ErrorCode::Format, "header flags must be zero");
    if (hres != 0) fail(ErrorCode::Format, "header reserved field must be zero");
    if (req & ~kKnownRequired) fail(ErrorCode::UnsupportedVersion, "artifact requires unknown features");
    if (fsize != size) fail(ErrorCode::Format, "file size mismatch (truncated or extended file)");
    if (nsec == 0 || nsec > o.max_sections) fail(ErrorCode::Format, "invalid section count");
    if (toff != kHeaderSize) fail(ErrorCode::Format, "section table must follow the header");
    uint64_t table_end = detail::checked_add_u64(toff, uint64_t(nsec) * kEntrySize);
    if (table_end > size) fail(ErrorCode::Format, "section table extends past end of file");
    if (crc32(base + toff, size_t(table_end - toff)) != table_crc)
        fail(ErrorCode::Integrity, "section table checksum mismatch");

    std::map<uint32_t, SectionInfo> by_kind;
    for (uint32_t i = 0; i < nsec; ++i) {
        const uint8_t* e = base + toff + uint64_t(i) * kEntrySize;
        SectionInfo s{ld32(e), ld32(e + 4), ld32(e + 32), ld32(e + 36), ld64(e + 8), ld64(e + 16), ld64(e + 24)};
        for (int k = 40; k < 48; ++k)
            if (e[k] != 0) fail(ErrorCode::Format, "section reserved bytes must be zero");
        if (by_kind.count(s.kind)) fail(ErrorCode::Format, "duplicate section kind " + std::to_string(s.kind));
        if (s.kind > SEC_SIGNATURE && s.kind < 0x8000)
            fail(ErrorCode::UnsupportedVersion, "unknown required section kind " + std::to_string(s.kind));
        if (s.alignment == 0 || (s.alignment & (s.alignment - 1)) || s.alignment > 4096)
            fail(ErrorCode::Format, "invalid section alignment");
        if (s.offset % s.alignment) fail(ErrorCode::Format, "misaligned section");
        if (s.offset < table_end || s.offset > size || s.stored_size > size - s.offset)
            fail(ErrorCode::Format, "section " + std::to_string(s.kind) + " lies outside the file");
        if (s.flags & ~0xFu) fail(ErrorCode::Format, "unknown section flags");
        uint32_t comp = s.flags & 0xF;
        if (comp > 1) fail(ErrorCode::UnsupportedVersion, "unknown compression codec");
        if (comp == 0 && s.uncompressed_size != s.stored_size) fail(ErrorCode::Format, "section size mismatch");
        if (comp != 0)
            fail(ErrorCode::UnsupportedVersion,
                 "compressed sections are not memory-mappable; the Python loader expands them before native loading");
        by_kind[s.kind] = s;
        sections_.push_back(s);
    }
    // Overlap check
    {
        std::vector<SectionInfo> v = sections_;
        std::sort(v.begin(), v.end(), [](const SectionInfo& a, const SectionInfo& b) { return a.offset < b.offset; });
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i - 1].offset + v[i - 1].stored_size > v[i].offset) fail(ErrorCode::Format, "sections overlap");
        // Every byte not inside a section (alignment padding) must be zero, so that
        // no byte of the file escapes validation.
        uint64_t pos = table_end;
        for (const auto& s : v) {
            for (uint64_t q = pos; q < s.offset; ++q)
                if (base[q] != 0) fail(ErrorCode::Format, "non-zero padding byte at offset " + std::to_string(q));
            pos = s.offset + s.stored_size;
        }
        if (pos != size) fail(ErrorCode::Format, "unaccounted trailing bytes after the last section");
    }
    for (uint32_t k : {SEC_META, SEC_GRAPH, SEC_INDEX, SEC_DATA})
        if (!by_kind.count(k)) fail(ErrorCode::Format, "required section " + std::to_string(k) + " missing");
    if (by_kind.count(SEC_SIGNATURE) && !by_kind.count(SEC_INTEGRITY))
        fail(ErrorCode::Format, "signature section without integrity section");
    // The checksummed header declares which protection sections exist (bit 0 integrity,
    // bit 1 signature), so a damaged table entry cannot hide them.
    if (((opt & 1u) != 0) != (by_kind.count(SEC_INTEGRITY) != 0))
        fail(ErrorCode::Integrity, "integrity section presence does not match the header");
    if (((opt & 2u) != 0) != (by_kind.count(SEC_SIGNATURE) != 0))
        fail(ErrorCode::Integrity, "signature section presence does not match the header");
    if (o.verify_checksums) {
        for (const auto& s : sections_)
            if (crc32(base + s.offset, s.stored_size) != s.crc32)
                fail(ErrorCode::Integrity, "section " + std::to_string(s.kind) + " checksum mismatch");
        checksums_verified_ = true;
    }

    const SectionInfo& sm = by_kind[SEC_META];
    metadata_.assign(reinterpret_cast<const char*>(base + sm.offset), sm.stored_size);

    // ---- graph
    {
        const SectionInfo& sg = by_kind[SEC_GRAPH];
        Cursor c(base + sg.offset, sg.stored_size, o, "graph");
        if (c.u32() != 1) fail(ErrorCode::UnsupportedVersion, "unsupported graph encoding version");
        opset_domain_ = c.str();
        opset_version_ = c.u32();
        if (opset_domain_ != "mle" || opset_version_ != 1)
            fail(ErrorCode::UnsupportedVersion, "unsupported opset " + opset_domain_ + ":" + std::to_string(opset_version_));
        uint32_t ni = c.count(1u << 16, 6, "inputs");
        for (uint32_t i = 0; i < ni; ++i) inputs_.push_back(read_value_info(c, o));
        uint32_t no = c.count(1u << 16, 6, "outputs");
        for (uint32_t i = 0; i < no; ++i) outputs_.push_back(read_value_info(c, o));
        uint32_t nn = c.count(o.max_nodes, 20, "nodes");
        nodes_.reserve(nn);
        for (uint32_t i = 0; i < nn; ++i) {
            Node n;
            n.op_type = c.str();
            n.name = c.str();
            uint32_t a = c.count(1u << 16, 4, "node inputs");
            for (uint32_t j = 0; j < a; ++j) n.inputs.push_back(c.str());
            uint32_t b = c.count(1u << 16, 4, "node outputs");
            for (uint32_t j = 0; j < b; ++j) n.outputs.push_back(c.str());
            uint32_t na = c.count(1u << 16, 5, "attributes");
            for (uint32_t j = 0; j < na; ++j) {
                std::string key = c.str();
                Attr at;
                at.kind = static_cast<Attr::Kind>(c.u8());
                switch (at.kind) {
                    case Attr::Int: at.i = c.i64(); break;
                    case Attr::Float: at.f = c.f64(); break;
                    case Attr::String: at.s = c.str(); break;
                    case Attr::Ints: case Attr::Floats: {
                        uint32_t k = c.u32();
                        if (k > o.max_attr_elems) fail(ErrorCode::Format, "attribute too large");
                        c.need(uint64_t(k) * 8);
                        for (uint32_t q = 0; q < k; ++q) {
                            if (at.kind == Attr::Ints) at.ints.push_back(c.i64());
                            else at.floats.push_back(c.f64());
                        }
                        break;
                    }
                    case Attr::Strings: {
                        uint32_t k = c.count(o.max_attr_elems, 4, "strings");
                        for (uint32_t q = 0; q < k; ++q) at.strings.push_back(c.str());
                        break;
                    }
                    default: fail(ErrorCode::Format, "unknown attribute type");
                }
                if (!n.attrs.emplace(key, std::move(at)).second)
                    fail(ErrorCode::Format, "duplicate attribute '" + key + "'");
            }
            nodes_.push_back(std::move(n));
        }
        c.done();
    }

    // ---- tensors (zero-copy views into the storage)
    {
        const SectionInfo& sd = by_kind[SEC_DATA];
        const SectionInfo& si = by_kind[SEC_INDEX];
        Cursor c(base + si.offset, si.stored_size, o, "tensor index");
        uint32_t nt = c.count(o.max_tensors, 24, "tensors");
        for (uint32_t i = 0; i < nt; ++i) {
            std::string name = c.str();
            uint8_t dt = c.u8(), rank = c.u8();
            uint16_t res = c.u16();
            if (res) fail(ErrorCode::Format, "tensor index reserved field must be zero");
            if (!dtype_valid(dt)) fail(ErrorCode::Format, "tensor '" + name + "' has invalid dtype");
            if (rank > o.max_rank) fail(ErrorCode::Format, "tensor '" + name + "' rank exceeds limit");
            std::vector<int64_t> shape;
            uint64_t count = 1;
            for (int r = 0; r < rank; ++r) {
                uint64_t d = c.u64();
                if (d > (1ull << 62)) fail(ErrorCode::Format, "tensor dimension too large");
                if (d != 0 && count > (1ull << 62) / d) fail(ErrorCode::Format, "tensor element count overflows");
                count *= d;
                shape.push_back(static_cast<int64_t>(d));
            }
            uint64_t off = c.u64(), nbytes = c.u64();
            DType dtype = static_cast<DType>(dt);
            if (count > (1ull << 62) / dtype_size(dtype) || count * dtype_size(dtype) != nbytes)
                fail(ErrorCode::Format, "tensor '" + name + "' byte size does not match its shape");
            if (off % kTensorAlign) fail(ErrorCode::Format, "tensor '" + name + "' is misaligned");
            if (off > sd.stored_size || nbytes > sd.stored_size - off)
                fail(ErrorCode::Format, "tensor '" + name + "' lies outside the tensor data section");
            Tensor t;
            t.dtype = dtype;
            t.shape = std::move(shape);
            t.data = base + sd.offset + off;
            t.owner = storage_;
            if (!initializers_.emplace(name, std::move(t)).second)
                fail(ErrorCode::Format, "duplicate tensor '" + name + "'");
        }
        c.done();
    }
}

}  // namespace mle
