// v3_shared_tiled.cuh — ÉTAPE 3b : shared memory + tiling (TILE ∈ {8,16,32}).
// STATUT : SQUELETTE. Les lanceurs de stage (v3_launch_scores / v3_launch_pv) sont
// exportés pour être réutilisés par la version 4 (softmax par réductions).
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// Bloc = TILE×TILE threads. Chaque bloc calcule une tuile TILE×TILE de S.
template <int TILE>
__global__ void v3_scores_tiled_kernel(const float* Q, const float* K, float* S, int N, int D, float scale);

// Bloc = TILE×TILE threads. Chaque bloc calcule une tuile TILE×TILE de O (produit P·V tuilé sur j).
template <int TILE>
__global__ void v3_pv_tiled_kernel(const float* P, const float* V, float* O, int N, int D);

// softmax en place, 1 warp = 1 ligne (réutilise l'idée de v2).
__global__ void v3_softmax_kernel(float* S, int N);

// Lanceurs de stages : dispatch sur cfg.tile ∈ {8,16,32}, InvalidArgument sinon.
Status v3_launch_scores(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                        const LaunchConfig& cfg, cudaStream_t stream);
Status v3_launch_softmax(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                         const LaunchConfig& cfg, cudaStream_t stream);
Status v3_launch_pv(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                    const LaunchConfig& cfg, cudaStream_t stream);
Status v3_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
