#include "attention/registry.h"
#include <cstring>
#include "attention/cpu_attention.h"
#include "attention/cuda_attention.h"
#include "attention/matrix.h"

namespace attn {

const std::vector<ImplInfo>& all_implementations() {
    // name, description, backend, step, fn, uses_tile, uses_threads
    static const std::vector<ImplInfo> impls = {
        {"cpu_seq", "CPU séquentielle (référence de performance)", Backend::CPU, 1, attention_cpu_seq, false, false},
        {"cpu_omp", "CPU OpenMP", Backend::CPU, 1, attention_cpu_omp, false, false},
        {"cuda_v1_baseline", "CUDA naïf : 3 kernels séparés", Backend::CUDA, 2, attention_cuda_v1_baseline, false, false},
        {"cuda_v2_coalesced", "CUDA accès coalescés (K transposée), sans shared memory", Backend::CUDA, 3, attention_cuda_v2_coalesced, false, true},
        {"cuda_v3_shared_tiled", "CUDA shared memory + tiling", Backend::CUDA, 3, attention_cuda_v3_shared_tiled, true, true},
        {"cuda_v3_shared_padded", "CUDA tiling + padding anti bank-conflicts", Backend::CUDA, 3, attention_cuda_v3_shared_padded, true, true},
        {"cuda_v4_softmax_reduction", "CUDA softmax par réductions parallèles", Backend::CUDA, 4, attention_cuda_v4_softmax_reduction, true, true},
        {"cuda_v5_fused_rows", "CUDA fusion : 1 bloc/ligne, scores en shared memory", Backend::CUDA, 5, attention_cuda_v5_fused_rows, false, true},
        {"cuda_v5_fused_online", "CUDA fusion : online softmax par tuiles", Backend::CUDA, 5, attention_cuda_v5_fused_online, true, true},
    };
    return impls;
}

const ImplInfo* find_implementation(const std::string& name) {
    for (const ImplInfo& i : all_implementations())
        if (name == i.name) return &i;
    return nullptr;
}

ImplState probe_implementation(const ImplInfo& impl) {
    AttentionDims d;
    d.seq_len = 8;
    d.head_dim = 8;
    Matrix Q(8, 8), K(8, 8), V(8, 8), O(8, 8);
    Q.fill_random(1); K.fill_random(2); V.fill_random(3);
    LaunchConfig cfg;
    Status s = impl.fn(Q.data(), K.data(), V.data(), O.data(), d, cfg, nullptr);
    switch (s) {
        case Status::Ok: return ImplState::Ready;
        case Status::NotImplemented: return ImplState::Skeleton;
        case Status::NotCompiled: return ImplState::NotCompiled;
        case Status::NoDevice: return ImplState::NoDevice;
        default: return ImplState::Error;
    }
}

const char* to_string(ImplState s) {
    switch (s) {
        case ImplState::Ready: return "READY";
        case ImplState::Skeleton: return "SKELETON";
        case ImplState::NotCompiled: return "NOT_COMPILED";
        case ImplState::NoDevice: return "NO_DEVICE";
        case ImplState::Error: return "ERROR";
    }
    return "?";
}

}  // namespace attn
