// v4_softmax_reduction.cuh — ÉTAPE 4 : softmax par réductions parallèles (1 bloc = 1 ligne).
// STATUT : SQUELETTE. Les produits matriciels réutilisent les lanceurs de v3_shared_tiled.
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// 1 bloc par ligne de S (gridDim.x = N). Mémoire partagée dynamique : blockDim.x * sizeof(float).
//   Phase 1 : max de la ligne (réduction)   Phase 2 : exp + somme (réduction)   Phase 3 : normalisation
__global__ void v4_softmax_block_kernel(float* S, int N);

Status v4_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
