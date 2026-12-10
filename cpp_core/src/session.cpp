// Graph validation, execution planning and execution.
#include "internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <queue>
#include <unordered_map>

namespace mle {

// ------------------------------------------------------------ Node attrs
namespace {
const Attr* find_attr(const Node& n, const std::string& k, Attr::Kind want) {
    auto it = n.attrs.find(k);
    if (it == n.attrs.end()) return nullptr;
    if (it->second.kind != want)
        fail(ErrorCode::Graph, n.op_type + " '" + n.name + "': attribute '" + k + "' has the wrong type");
    return &it->second;
}
}  // namespace

int64_t Node::attr_int(const std::string& k, int64_t def) const {
    const Attr* a = find_attr(*this, k, Attr::Int);
    return a ? a->i : def;
}
double Node::attr_float(const std::string& k, double def) const {
    auto it = attrs.find(k);
    if (it != attrs.end() && it->second.kind == Attr::Int) return static_cast<double>(it->second.i);
    const Attr* a = find_attr(*this, k, Attr::Float);
    return a ? a->f : def;
}
std::string Node::attr_string(const std::string& k, const std::string& def) const {
    const Attr* a = find_attr(*this, k, Attr::String);
    return a ? a->s : def;
}
std::vector<int64_t> Node::attr_ints(const std::string& k) const {
    const Attr* a = find_attr(*this, k, Attr::Ints);
    return a ? a->ints : std::vector<int64_t>{};
}
std::vector<double> Node::attr_floats(const std::string& k) const {
    auto it = attrs.find(k);
    if (it != attrs.end() && it->second.kind == Attr::Ints)
        return std::vector<double>(it->second.ints.begin(), it->second.ints.end());
    const Attr* a = find_attr(*this, k, Attr::Floats);
    return a ? a->floats : std::vector<double>{};
}

// ------------------------------------------------------------------ plan
struct Session::Plan {
    struct Step {
        const Node* node;
        const KernelInfo* kernel;
        std::vector<int> in;   // slot index or -1 for absent optional input
        std::vector<int> out;  // slot index or -1 for unused output
        std::vector<int> free_after;
        bool needs_runtime_validation = false;
    };
    std::unordered_map<std::string, int> slot_of;
    std::vector<std::string> slot_name;
    std::vector<int> input_slots;                 // graph inputs
    std::vector<std::pair<int, const Tensor*>> const_slots;
    std::vector<Step> steps;
    std::vector<bool> is_graph_output;
};

static int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::atoi(v);
}

Session::Session(std::shared_ptr<const Model> model, SessionOptions opts) : model_(std::move(model)), opts_(opts) {
    if (!model_) fail(ErrorCode::InvalidArgument, "null model");
    plan_.reset(new Plan());
    Plan& p = *plan_;
    const Model& m = *model_;
    auto define = [&](const std::string& name, const std::string& what) -> int {
        if (name.empty()) fail(ErrorCode::Graph, what + " has an empty name");
        if (p.slot_of.count(name)) fail(ErrorCode::Graph, "value '" + name + "' is defined more than once");
        int s = static_cast<int>(p.slot_name.size());
        p.slot_of[name] = s;
        p.slot_name.push_back(name);
        return s;
    };
    for (const auto& vi : m.inputs()) p.input_slots.push_back(define(vi.name, "graph input"));
    // Deterministic order for initializers
    std::vector<std::string> init_names;
    for (const auto& kv : m.initializers()) init_names.push_back(kv.first);
    std::sort(init_names.begin(), init_names.end());
    for (const auto& n : init_names) p.const_slots.emplace_back(define(n, "initializer"), &m.initializers().at(n));

    const auto& nodes = m.nodes();
    std::vector<std::vector<int>> node_out_slots(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Node& n = nodes[i];
        const KernelInfo* k = find_kernel(n.op_type);
        if (!k) fail(ErrorCode::UnsupportedOperator, "operator '" + n.op_type + "' is not implemented by the native CPU provider");
        int ni = static_cast<int>(n.inputs.size());
        if (ni < k->min_inputs || ni > k->max_inputs)
            fail(ErrorCode::Graph, n.op_type + " '" + n.name + "': wrong number of inputs (" + std::to_string(ni) + ")");
        for (int j = 0; j < k->min_inputs; ++j)
            if (n.inputs[size_t(j)].empty()) fail(ErrorCode::Graph, n.op_type + " '" + n.name + "': required input is empty");
        if (static_cast<int>(n.outputs.size()) != k->num_outputs)
            fail(ErrorCode::Graph, n.op_type + " '" + n.name + "': wrong number of outputs");
        for (const auto& o : n.outputs) node_out_slots[i].push_back(o.empty() ? -1 : define(o, "node output"));
    }
    // Producer map and topological order (Kahn; stable by original index)
    std::vector<int> producer(p.slot_name.size(), -1);
    for (size_t i = 0; i < nodes.size(); ++i)
        for (int s : node_out_slots[i])
            if (s >= 0) producer[size_t(s)] = static_cast<int>(i);
    std::vector<std::vector<int>> users(nodes.size());
    std::vector<int> indeg(nodes.size(), 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        std::vector<int> deps;
        for (const auto& x : nodes[i].inputs) {
            if (x.empty()) continue;
            auto it = p.slot_of.find(x);
            if (it == p.slot_of.end())
                fail(ErrorCode::Graph, nodes[i].op_type + " '" + nodes[i].name + "' reads undefined value '" + x + "'");
            int pr = producer[size_t(it->second)];
            if (pr >= 0 && std::find(deps.begin(), deps.end(), pr) == deps.end()) deps.push_back(pr);
        }
        indeg[i] = static_cast<int>(deps.size());
        for (int d : deps) users[size_t(d)].push_back(static_cast<int>(i));
    }
    std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
    for (size_t i = 0; i < nodes.size(); ++i)
        if (indeg[i] == 0) ready.push(static_cast<int>(i));
    std::vector<int> order;
    while (!ready.empty()) {
        int i = ready.top();
        ready.pop();
        order.push_back(i);
        for (int u : users[size_t(i)])
            if (--indeg[size_t(u)] == 0) ready.push(u);
    }
    if (order.size() != nodes.size()) fail(ErrorCode::Graph, "graph contains a cycle");

    p.is_graph_output.assign(p.slot_name.size(), false);
    for (const auto& vi : m.outputs()) {
        auto it = p.slot_of.find(vi.name);
        if (it == p.slot_of.end()) fail(ErrorCode::Graph, "graph output '" + vi.name + "' is never produced");
        p.is_graph_output[size_t(it->second)] = true;
    }
    std::vector<int> last_use(p.slot_name.size(), -1);
    for (size_t step = 0; step < order.size(); ++step) {
        const Node& n = nodes[size_t(order[step])];
        Plan::Step st;
        st.node = &n;
        st.kernel = find_kernel(n.op_type);
        for (const auto& x : n.inputs) {
            int s = x.empty() ? -1 : p.slot_of.at(x);
            st.in.push_back(s);
            if (s >= 0) last_use[size_t(s)] = static_cast<int>(step);
        }
        st.out = node_out_slots[size_t(order[step])];
        p.steps.push_back(std::move(st));
    }
    // Free intermediates (not inputs/initializers/graph outputs) after their last use.
    for (size_t s = 0; s < last_use.size(); ++s) {
        if (last_use[s] < 0 || p.is_graph_output[s] || producer[s] < 0) continue;
        p.steps[size_t(last_use[s])].free_after.push_back(static_cast<int>(s));
    }
    // Static validation of kernels whose parameter inputs are initializers.
    for (auto& st : p.steps) {
        if (!st.kernel->validate_static) continue;
        std::vector<const Tensor*> consts(st.in.size(), nullptr);
        bool all_const = true;
        for (size_t j = 1; j < st.in.size(); ++j) {
            const std::string& name = st.node->inputs[j];
            auto it = m.initializers().find(name);
            if (it == m.initializers().end()) { all_const = false; break; }
            consts[j] = &it->second;
        }
        if (all_const) st.kernel->validate_static(*st.node, consts);
        else st.needs_runtime_validation = true;
    }

    int threads = opts_.num_threads;
    if (threads <= 0) threads = env_int("MLE_NUM_THREADS", 0);
    if (threads <= 0) threads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
    pool_.reset(new ThreadPool(threads));
    const CpuFeatures& f = cpu_features();
    simd_ = f.avx2 && f.fma && !opts_.force_scalar && env_int("MLE_FORCE_SCALAR", 0) == 0 &&
            simd::avx2_dot4_f64() != nullptr;
}

Session::~Session() = default;

int Session::num_threads() const { return pool_ ? pool_->size() : 1; }
const char* Session::kernel_isa() const { return simd_ ? "avx2-fma" : "scalar"; }

std::vector<Tensor> Session::run(const std::vector<std::pair<std::string, Tensor>>& feeds,
                                 const std::vector<std::string>& output_names, RunStats* stats) const {
    const Plan& p = *plan_;
    const Model& m = *model_;
    MemoryAccountant mem(opts_.memory_limit_bytes);
    std::vector<Tensor> values(p.slot_name.size());
    std::vector<bool> have(p.slot_name.size(), false);
    for (const auto& c : p.const_slots) { values[size_t(c.first)] = *c.second; have[size_t(c.first)] = true; }

    std::unordered_map<std::string, const Tensor*> feed_map;
    for (const auto& f : feeds) {
        if (!feed_map.emplace(f.first, &f.second).second) fail(ErrorCode::InvalidArgument, "input '" + f.first + "' fed twice");
    }
    for (size_t i = 0; i < m.inputs().size(); ++i) {
        const ValueInfo& vi = m.inputs()[i];
        auto it = feed_map.find(vi.name);
        if (it == feed_map.end()) fail(ErrorCode::InvalidArgument, "missing input '" + vi.name + "'");
        const Tensor& t = *it->second;
        if (t.dtype != vi.dtype)
            fail(ErrorCode::InvalidArgument, "input '" + vi.name + "' must have dtype " + dtype_name(vi.dtype) +
                                                 ", got " + dtype_name(t.dtype));
        if (t.rank() != vi.dims.size())
            fail(ErrorCode::InvalidArgument, "input '" + vi.name + "' must have rank " + std::to_string(vi.dims.size()));
        for (size_t d = 0; d < vi.dims.size(); ++d)
            if (vi.dims[d] >= 0 && vi.dims[d] != t.shape[d])
                fail(ErrorCode::InvalidArgument, "input '" + vi.name + "' dimension " + std::to_string(d) + " must be " +
                                                     std::to_string(vi.dims[d]));
        if (t.numel() > 0 && !t.data) fail(ErrorCode::InvalidArgument, "input '" + vi.name + "' has no data");
        values[size_t(p.input_slots[i])] = t;
        values[size_t(p.input_slots[i])].session_owned = false;
        have[size_t(p.input_slots[i])] = true;
        feed_map.erase(it);
    }
    if (!feed_map.empty()) fail(ErrorCode::InvalidArgument, "unknown input '" + feed_map.begin()->first + "'");

    std::vector<int> want;
    if (output_names.empty()) {
        for (const auto& vi : m.outputs()) want.push_back(p.slot_of.at(vi.name));
    } else {
        for (const auto& n : output_names) {
            auto it = p.slot_of.find(n);
            if (it == p.slot_of.end()) fail(ErrorCode::InvalidArgument, "unknown output '" + n + "'");
            want.push_back(it->second);
        }
    }
    std::vector<bool> keep(p.slot_name.size(), false);
    for (int w : want) keep[size_t(w)] = true;

    if (stats) stats->nodes.clear();
    for (const auto& st : p.steps) {
        std::vector<const Tensor*> ins;
        ins.reserve(st.in.size());
        for (int s : st.in) {
            if (s < 0) { ins.push_back(nullptr); continue; }
            if (!have[size_t(s)]) fail(ErrorCode::Internal, "value '" + p.slot_name[size_t(s)] + "' used before definition");
            ins.push_back(&values[size_t(s)]);
        }
        if (st.needs_runtime_validation) st.kernel->validate_static(*st.node, ins);
        std::vector<Tensor> outs(st.out.size());
        KernelContext ctx{*st.node, pool_.get(), &mem, simd_};
        auto t0 = std::chrono::steady_clock::now();
        st.kernel->fn(ctx, ins, outs);
        if (stats && opts_.profile) {
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            stats->nodes.push_back({st.node->op_type, st.node->name, us});
        }
        for (size_t j = 0; j < st.out.size(); ++j) {
            if (st.out[j] < 0) continue;
            values[size_t(st.out[j])] = std::move(outs[j]);
            have[size_t(st.out[j])] = true;
        }
        for (int s : st.free_after)
            if (!keep[size_t(s)]) values[size_t(s)] = Tensor();  // release intermediate early
    }
    if (stats) stats->peak_bytes = mem.peak();
    std::vector<Tensor> result;
    for (int w : want) {
        if (!have[size_t(w)]) fail(ErrorCode::Internal, "output not computed");
        result.push_back(values[size_t(w)]);
    }
    return result;
}

}  // namespace mle
