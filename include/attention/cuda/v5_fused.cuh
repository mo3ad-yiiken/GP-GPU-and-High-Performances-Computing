// v5_fused.cuh — ÉTAPE 5 : fusion de kernels.
// STATUT : SQUELETTE. Aucune matrice S (N×N) n'est écrite en mémoire globale.
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// Variante A : 1 bloc par ligne de Q. La ligne de scores (N floats) vit en shared memory.
//   Mémoire partagée dynamique : (N + blockDim.x) * sizeof(float)   → N borné par la shared memory.
__global__ void v5_fused_rows_kernel(const float* Q, const float* K, const float* V, float* O,
                                     int N, int D, float scale);

// Variante B : « online softmax » par tuiles de clés (principe de FlashAttention). N quelconque.
//   Bloc = TILE×TILE threads, 1 bloc = TILE lignes de Q. Mémoire partagée dynamique : voir lanceur.
template <int TILE>
__global__ void v5_fused_online_kernel(const float* Q, const float* K, const float* V, float* O,
                                       int N, int D, float scale);

Status v5_rows_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                      const LaunchConfig& cfg, cudaStream_t stream);
Status v5_online_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                        const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
