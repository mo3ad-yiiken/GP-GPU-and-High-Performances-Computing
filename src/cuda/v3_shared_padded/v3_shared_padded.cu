// =============================================================================
//  v3_shared_padded.cu — ÉTAPE 3c : suppression des bank conflicts par padding.
//  STATUT : SQUELETTE (corps des kernels = TODO).
//
//  Rappel : la shared memory est organisée en 32 banques de 4 octets ; le mot d'adresse a est
//  dans la banque (a mod 32). Si k threads d'un warp visent des mots DIFFÉRENTS d'une même banque,
//  l'accès est sérialisé en k passes (conflit k-way). Lire une colonne d'un tableau [32][32]
//  = 32 mots espacés de 32 → même banque → conflit 32-way. Avec [32][33], l'espacement est 33
//  → 32 banques distinctes → aucun conflit.
// =============================================================================
#include "attention/cuda/v3_shared_padded.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kKernelsImplemented = false;
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3c.1) — v3p_scores_tiled_kernel<TILE>
//   Copier v3_scores_tiled_kernel puis remplacer les déclarations par
//       __shared__ float Qs[TILE][TILE + 1]; __shared__ float Ks[TILE][TILE + 1];
//   Ne RIEN changer d'autre (isoler l'effet du padding). Vérifier avec Nsight Compute :
//   l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld (doit tomber ~0 pour Ks[tx][k]).
//   Coût du padding : TILE extra floats par tile (négligeable) — le noter dans le rapport.
// -----------------------------------------------------------------------------
template <int TILE>
__global__ void v3p_scores_tiled_kernel(const float* Q, const float* K, float* S, int N, int D, float scale) {
    (void)Q; (void)K; (void)S; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3c.2) — v3p_pv_tiled_kernel<TILE>
//   Idem avec Ps[TILE][TILE+1], Vs[TILE][TILE+1]. Ici le gain attendu est faible voire nul
//   (pas de conflit en v3) : le MESURER et l'expliquer plutôt que de le supposer.
// -----------------------------------------------------------------------------
template <int TILE>
__global__ void v3p_pv_tiled_kernel(const float* P, const float* V, float* O, int N, int D) {
    (void)P; (void)V; (void)O; (void)N; (void)D;
    ATTN_KERNEL_TODO();
}

// TODO(ÉTAPE 3c.3) — softmax warp-par-ligne, identique à v3_softmax_kernel (pas de shared memory).
__global__ void v3p_softmax_kernel(float* S, int N) {
    (void)S; (void)N;
    ATTN_KERNEL_TODO();
}

template <int T>
static Status run_t(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                    const LaunchConfig& cfg, cudaStream_t s) {
    const int N = d.seq_len, D = d.head_dim;
    dim3 block(T, T);

    dim3 grid_s((N + T - 1) / T, (N + T - 1) / T);
    v3p_scores_tiled_kernel<T><<<grid_s, block, 0, s>>>(ws.Q.get(), ws.K.get(), ws.S.get(), N, D, d.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());

    const int warps = cfg.threads / 32;
    v3p_softmax_kernel<<<(N + warps - 1) / warps, cfg.threads, 0, s>>>(ws.S.get(), N);
    ATTN_CUDA_CHECK(cudaGetLastError());

    dim3 grid_pv((D + T - 1) / T, (N + T - 1) / T);
    v3p_pv_tiled_kernel<T><<<grid_pv, block, 0, s>>>(ws.S.get(), ws.V.get(), ws.O.get(), N, D);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v3p_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                  const LaunchConfig& cfg, cudaStream_t s) {
    switch (cfg.tile) {
        case 8: return run_t<8>(ws, d, cfg, s);
        case 16: return run_t<16>(ws, d, cfg, s);
        case 32: return run_t<32>(ws, d, cfg, s);
        default: return Status::InvalidArgument;
    }
}

Status attention_cuda_v3_shared_padded(const float* Q, const float* K, const float* V, float* O,
                                       const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kKernelsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = true;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v3p_launch, t);
}

}  // namespace attn
