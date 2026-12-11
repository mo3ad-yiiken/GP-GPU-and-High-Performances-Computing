// v2_coalesced.cuh — ÉTAPE 3a : accès mémoire coalescés (sans shared memory).
// STATUT : SQUELETTE.
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// Kt[d*N + j] = K[j*D + d]     (K : [N×D]  →  Kt : [D×N])
__global__ void v2_transpose_kernel(const float* K, float* Kt, int N, int D);
// S[i][j] = scale * Σ_k Q[i][k]·Kt[k][j]  — threads consécutifs en j → lectures Kt coalescées
__global__ void v2_scores_kernel(const float* Q, const float* Kt, float* S, int N, int D, float scale);
// softmax en place, 1 WARP = 1 ligne : les 32 lanes parcourent la ligne avec un pas de 32 (coalescé)
__global__ void v2_softmax_warp_kernel(float* S, int N);
// O = P·V, même schéma que v1 mais avec blocs choisis pour la coalescence
__global__ void v2_pv_kernel(const float* P, const float* V, float* O, int N, int D);

Status v2_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
