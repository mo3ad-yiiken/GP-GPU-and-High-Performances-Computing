// v3_shared_padded.cuh — ÉTAPE 3c : tiling + padding (+1) contre les bank conflicts.
// STATUT : SQUELETTE. Variante CONSERVÉE SÉPARÉMENT de v3_shared_tiled pour comparaison directe.
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// Identiques à v3 mais avec des tuiles partagées déclarées [TILE][TILE+1].
template <int TILE>
__global__ void v3p_scores_tiled_kernel(const float* Q, const float* K, float* S, int N, int D, float scale);
template <int TILE>
__global__ void v3p_pv_tiled_kernel(const float* P, const float* V, float* O, int N, int D);
__global__ void v3p_softmax_kernel(float* S, int N);

Status v3p_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                  const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
