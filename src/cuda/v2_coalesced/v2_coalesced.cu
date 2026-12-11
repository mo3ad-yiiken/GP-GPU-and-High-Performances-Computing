// =============================================================================
//  v2_coalesced.cu — ÉTAPE 3a : coalescence des accès à la mémoire globale.
//  STATUT : SQUELETTE (corps des kernels = TODO). Idée : en v1, K[col*D+k] est lu avec un pas
//  de D par les threads d'un warp. On transpose K une fois (Kt) pour que les lectures soient
//  contiguës, et on affecte un warp entier à chaque ligne pour le softmax.
// =============================================================================
#include "attention/cuda/v2_coalesced.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kKernelsImplemented = false;
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3a.1) — v2_transpose_kernel
//   j = blockIdx.x*blockDim.x + threadIdx.x ; d = blockIdx.y*blockDim.y + threadIdx.y
//   if (j < N && d < D) Kt[d*N + j] = K[j*D + d];
//   Limite à mesurer : ici une des deux accès (lecture OU écriture) n'est pas coalescé.
//   Amélioration facultative (à garder dans un kernel séparé v2b si tentée) : transposition
//   par tuile via shared memory (lecture et écriture toutes deux coalescées).
// -----------------------------------------------------------------------------
__global__ void v2_transpose_kernel(const float* K, float* Kt, int N, int D) {
    (void)K; (void)Kt; (void)N; (void)D;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3a.2) — v2_scores_kernel
//   col = blockIdx.x*blockDim.x + threadIdx.x (dimension RAPIDE) ; row = blockIdx.y*blockDim.y + threadIdx.y
//   acc = Σ_k Q[row*D+k] * Kt[k*N+col]   → Kt : lecture coalescée ; Q : broadcast intra-warp
//   S[row*N+col] = acc*scale ; gardes sur row et col (N non multiple du bloc).
// -----------------------------------------------------------------------------
__global__ void v2_scores_kernel(const float* Q, const float* Kt, float* S, int N, int D, float scale) {
    (void)Q; (void)Kt; (void)S; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3a.3) — v2_softmax_warp_kernel  (1 warp = 1 ligne)
//   warp_in_block = threadIdx.x / 32 ; lane = threadIdx.x % 32
//   row = blockIdx.x * (blockDim.x/32) + warp_in_block ; if (row >= N) return; (tout le warp sort)
//   Chaque lane parcourt j = lane, lane+32, ... → lectures coalescées.
//   Maximum et somme du warp : réduction par __shfl_xor_sync(0xffffffff, v, offset) (offset 16→1).
//   Pas de shared memory ni de __syncthreads() nécessaires ici (réduction intra-warp).
//   C'est une première réduction « légère » ; l'étape 4 généralise à un bloc entier.
// -----------------------------------------------------------------------------
__global__ void v2_softmax_warp_kernel(float* S, int N) {
    (void)S; (void)N;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3a.4) — v2_pv_kernel
//   Mêmes formules que v1_pv_kernel ; vérifier que threadIdx.x parcourt les colonnes (c) de V/O
//   pour que V[j*D+c] et O[row*D+c] soient coalescés. Ajouter une garde sur row et c.
// -----------------------------------------------------------------------------
__global__ void v2_pv_kernel(const float* P, const float* V, float* O, int N, int D) {
    (void)P; (void)V; (void)O; (void)N; (void)D;
    ATTN_KERNEL_TODO();
}

Status v2_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream) {
    const int N = dims.seq_len, D = dims.head_dim;
    const dim3 block(32, 8);  // x = dimension rapide (32 = un warp)

    dim3 grid_t((N + block.x - 1) / block.x, (D + block.y - 1) / block.y);
    v2_transpose_kernel<<<grid_t, block, 0, stream>>>(ws.K.get(), ws.Kt.get(), N, D);
    ATTN_CUDA_CHECK(cudaGetLastError());

    dim3 grid_s((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    v2_scores_kernel<<<grid_s, block, 0, stream>>>(ws.Q.get(), ws.Kt.get(), ws.S.get(), N, D, dims.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());

    const int warps_per_block = cfg.threads / 32;
    v2_softmax_warp_kernel<<<(N + warps_per_block - 1) / warps_per_block, cfg.threads, 0, stream>>>(ws.S.get(), N);
    ATTN_CUDA_CHECK(cudaGetLastError());

    dim3 grid_pv((D + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    v2_pv_kernel<<<grid_pv, block, 0, stream>>>(ws.S.get(), ws.V.get(), ws.O.get(), N, D);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status attention_cuda_v2_coalesced(const float* Q, const float* K, const float* V, float* O,
                                   const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kKernelsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = true;
    opt.need_kt = true;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v2_launch, t);
}

}  // namespace attn
