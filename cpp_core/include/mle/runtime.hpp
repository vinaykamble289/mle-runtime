// MLE Runtime 3 — native C++ API.
//
// Ownership model
//   * Model    : immutable, shared (std::shared_ptr). Holds the read-only file
//                mapping; initializer tensors are zero-copy views into it.
//   * Session  : execution state bound to one Model. Session::run is safe to call
//                concurrently from several threads (all per-run state is local).
//   * Tensor   : dtype + shape + pointer + shared owner token keeping the memory
//                alive. Tensors produced by kernels are never mutated afterwards.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mle {

constexpr const char* kVersion = "3.0.0a1";
constexpr uint32_t kAbiVersion = 1;

enum class DType : uint8_t {
    F32 = 1, F64 = 2, F16 = 3, BF16 = 4, I8 = 5, U8 = 6, I16 = 7, I32 = 8, I64 = 9, BOOL = 10
};
size_t dtype_size(DType d);
const char* dtype_name(DType d);
bool dtype_valid(uint8_t code);

enum class ErrorCode : int {
    Ok = 0, Format = 1, Integrity = 2, UnsupportedVersion = 3, Graph = 4,
    UnsupportedOperator = 5, Inference = 6, ResourceLimit = 7, Io = 8, InvalidArgument = 9,
    Internal = 10
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& msg) : std::runtime_error(msg), code_(code) {}
    ErrorCode code() const noexcept { return code_; }
private:
    ErrorCode code_;
};

[[noreturn]] void fail(ErrorCode code, const std::string& msg);

// ------------------------------------------------------------------ Tensor
struct Tensor {
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    const void* data = nullptr;
    std::shared_ptr<const void> owner;  // keeps `data` alive; may be null for borrowed views
    bool session_owned = false;         // freshly allocated by a session kernel

    int64_t numel() const;
    size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype); }
    size_t rank() const { return shape.size(); }
    template <class T> const T* ptr() const { return static_cast<const T*>(data); }
    template <class T> T* mutable_ptr() const { return static_cast<T*>(const_cast<void*>(data)); }

    // 64-byte aligned, zero-initialised allocation, accounted against `accountant`.
    static Tensor allocate(DType dtype, std::vector<int64_t> shape, class MemoryAccountant* accountant = nullptr);
    // Borrow external memory; caller guarantees lifetime for the duration of use.
    static Tensor borrow(DType dtype, std::vector<int64_t> shape, const void* data);
    Tensor reshaped(std::vector<int64_t> new_shape) const;  // shares memory
};

// Thread-safe running byte counter with an optional hard limit.
class MemoryAccountant {
public:
    explicit MemoryAccountant(size_t limit = 0) : limit_(limit) {}
    void acquire(size_t n);
    void release(size_t n) noexcept;
    size_t current() const noexcept;
    size_t peak() const noexcept;
    void reset_peak() noexcept;
    // Returns a callable releasing bytes that stays valid after this object is destroyed.
    std::shared_ptr<void> release_token() const;
    static void release_with(const std::shared_ptr<void>& token, size_t n) noexcept;
private:
    size_t limit_;
    struct Impl;
    std::shared_ptr<Impl> impl_ = make_impl();
    static std::shared_ptr<Impl> make_impl();
};

// ------------------------------------------------------------------- Model
struct ValueInfo {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> dims;      // -1 = dynamic
    std::vector<std::string> symbols;
};

struct Attr {
    enum Kind : uint8_t { Int = 1, Float = 2, String = 3, Ints = 4, Floats = 5, Strings = 6 } kind = Int;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<int64_t> ints;
    std::vector<double> floats;
    std::vector<std::string> strings;
};

struct Node {
    std::string op_type;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::map<std::string, Attr> attrs;

    int64_t attr_int(const std::string& k, int64_t def) const;
    double attr_float(const std::string& k, double def) const;
    std::string attr_string(const std::string& k, const std::string& def) const;
    std::vector<int64_t> attr_ints(const std::string& k) const;
    std::vector<double> attr_floats(const std::string& k) const;
    bool has_attr(const std::string& k) const { return attrs.count(k) != 0; }
};

struct LoadOptions {
    bool verify_checksums = true;   // CRC-32 of every section (touches every page)
    uint32_t max_string = 1u << 16;
    uint32_t max_rank = 8;
    uint32_t max_nodes = 1u << 20;
    uint32_t max_tensors = 1u << 20;
    uint64_t max_attr_elems = 1ull << 28;
    uint32_t max_sections = 64;
};

struct SectionInfo {
    uint32_t kind, flags, crc32, alignment;
    uint64_t offset, stored_size, uncompressed_size;
};

class Model {
public:
    // Memory-map `utf8_path` read-only and parse it (Unicode paths supported on Windows).
    static std::shared_ptr<const Model> load_file(const std::string& utf8_path, const LoadOptions& opts = {});
    // Parse an in-memory image (copied into an owned 64-byte-aligned buffer).
    static std::shared_ptr<const Model> load_buffer(const void* data, size_t size, const LoadOptions& opts = {});

    const std::vector<ValueInfo>& inputs() const { return inputs_; }
    const std::vector<ValueInfo>& outputs() const { return outputs_; }
    const std::vector<Node>& nodes() const { return nodes_; }
    const std::unordered_map<std::string, Tensor>& initializers() const { return initializers_; }
    const std::string& metadata_json() const { return metadata_; }
    const std::string& opset_domain() const { return opset_domain_; }
    uint32_t opset_version() const { return opset_version_; }
    const std::vector<SectionInfo>& sections() const { return sections_; }
    uint16_t format_major() const { return major_; }
    uint16_t format_minor() const { return minor_; }
    uint64_t file_size() const { return size_; }
    bool memory_mapped() const { return mapped_; }
    bool checksums_verified() const { return checksums_verified_; }

private:
    Model() = default;
    void parse(const uint8_t* base, size_t size, const LoadOptions& opts);
    std::shared_ptr<const void> storage_;
    std::vector<ValueInfo> inputs_, outputs_;
    std::vector<Node> nodes_;
    std::unordered_map<std::string, Tensor> initializers_;
    std::string metadata_, opset_domain_;
    uint32_t opset_version_ = 0;
    std::vector<SectionInfo> sections_;
    uint16_t major_ = 0, minor_ = 0;
    uint64_t size_ = 0;
    bool mapped_ = false, checksums_verified_ = false;
};

// ----------------------------------------------------------------- Session
struct SessionOptions {
    int num_threads = 0;           // 0 = hardware concurrency (capped at 16); 1 = serial
    size_t memory_limit_bytes = 0; // 0 = unlimited; limits live intermediate tensors per run
    bool force_scalar = false;     // disable SIMD kernels (also env MLE_FORCE_SCALAR=1)
    bool profile = false;          // record per-node wall-clock timings
};

struct NodeProfile {
    std::string op_type, name;
    double micros = 0.0;
};

struct RunStats {
    size_t peak_bytes = 0;
    std::vector<NodeProfile> nodes;
};

class ThreadPool;

class Session {
public:
    Session(std::shared_ptr<const Model> model, SessionOptions opts = {});
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Feeds are matched by name; `output_names` empty = all graph outputs.
    std::vector<Tensor> run(const std::vector<std::pair<std::string, Tensor>>& feeds,
                            const std::vector<std::string>& output_names = {},
                            RunStats* stats = nullptr) const;

    const Model& model() const { return *model_; }
    const SessionOptions& options() const { return opts_; }
    int num_threads() const;
    const char* kernel_isa() const;  // "avx2-fma" or "scalar"

    struct Plan;
private:
    std::shared_ptr<const Model> model_;
    SessionOptions opts_;
    std::unique_ptr<Plan> plan_;
    std::unique_ptr<ThreadPool> pool_;
    bool simd_ = false;
};

// ------------------------------------------------------------- utilities
struct CpuFeatures {
    std::string arch;  // x86_64, arm64, other
    bool sse2 = false, sse41 = false, avx = false, avx2 = false, fma = false, avx512f = false, neon = false;
};
const CpuFeatures& cpu_features();
std::vector<std::string> supported_operators();
uint32_t crc32(const void* data, size_t n, uint32_t prev = 0);

}  // namespace mle
