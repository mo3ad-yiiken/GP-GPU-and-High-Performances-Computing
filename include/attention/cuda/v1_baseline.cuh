// v1_baseline.cuh — ÉTAPE 2 : déclarations des kernels de la baseline CUDA.
// STATUT : SQUELETTE (corps des kernels = TODO).
#pragma once
#include "attention/cuda_runner.cuh"

namespace attn {

// S[i][j] = scale * Σ_k Q[i][k]·K[j][k]      grille 2D, 1 thread = 1 élément de S
__global__ void v1_scores_kernel(const float* Q, const float* K, float* S, int N, int D, float scale);
// softmax en place, 1 thread = 1 ligne (version volontairement naïve)
__global__ void v1_softmax_kernel(float* S, int N);
// O[i][c] = Σ_j P[i][j]·V[j][c]               grille 2D, 1 thread = 1 élément de O
__global__ void v1_pv_kernel(const float* P, const float* V, float* O, int N, int D);

// Lanceurs de stage (réutilisables par d'autres versions pendant le développement en parallèle).
Status v1_launch_scores(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream);
Status v1_launch_softmax(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream);
Status v1_launch_pv(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream);

// Enchaîne les 3 kernels (utilisé par run_attention_on_device).
Status v1_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream);

}  // namespace attn
