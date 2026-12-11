// =============================================================================
//  cuda_attention.h — API HÔTE des implémentations GPU (header C++ pur : peut être
//  inclus par du code compilé avec g++, sans nvcc).
//
//  STATUT : chaque fonction est un SQUELETTE tant que `kKernelsImplemented` vaut
//           false dans son fichier .cu (elle renvoie alors Status::NotImplemented).
//           Si le projet est compilé sans CUDA, src/cuda_stub/ fournit des versions
//           qui renvoient Status::NotCompiled.
// =============================================================================
#pragma once
#include <cstddef>
#include <string>
#include "attention/common.h"

namespace attn {

struct CudaDeviceInfo {
    std::string name;
    int sm_major = 0, sm_minor = 0;
    int sm_count = 0;
    int max_threads_per_block = 0;
    int warp_size = 0;
    size_t global_mem_bytes = 0;
    size_t shared_mem_per_block = 0;        // défaut (48 KiB en général)
    size_t shared_mem_per_block_optin = 0;  // maximum après cudaFuncSetAttribute
    int cores_per_sm = 0;                   // cœurs FP32 par SM (selon la compute capability)
    double peak_gflops = 0.0;               // pic FP32 théorique, FMA = 2 flops
    double bandwidth_gbs = 0.0;             // bande passante DRAM théorique
};

bool cuda_is_compiled();                                    // ATTN_WITH_CUDA défini ?
Status cuda_query_device(int device, CudaDeviceInfo* info); // NoDevice si aucun GPU

// Étape 2 — baseline : 3 kernels naïfs (scores, softmax, P×V)
Status attention_cuda_v1_baseline(const float*, const float*, const float*, float*,
                                  const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 3a — accès coalescés (sans shared memory)
Status attention_cuda_v2_coalesced(const float*, const float*, const float*, float*,
                                   const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 3b — shared memory + tiling (tuiles 8/16/32)
Status attention_cuda_v3_shared_tiled(const float*, const float*, const float*, float*,
                                      const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 3c — idem + padding (+1) pour éviter les bank conflicts
Status attention_cuda_v3_shared_padded(const float*, const float*, const float*, float*,
                                       const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 4 — softmax par réductions parallèles (1 bloc / ligne)
Status attention_cuda_v4_softmax_reduction(const float*, const float*, const float*, float*,
                                           const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 5a — fusion : 1 bloc / ligne de Q, ligne de scores en shared memory (N limité)
Status attention_cuda_v5_fused_rows(const float*, const float*, const float*, float*,
                                    const AttentionDims&, const LaunchConfig&, Timings*);
// Étape 5b — fusion « online softmax » (type FlashAttention), N quelconque
Status attention_cuda_v5_fused_online(const float*, const float*, const float*, float*,
                                      const AttentionDims&, const LaunchConfig&, Timings*);

}  // namespace attn
