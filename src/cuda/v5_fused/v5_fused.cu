// =============================================================================
//  v5_fused.cu — ÉTAPE 5 : fusion Q·Kᵀ + softmax + P·V dans UN seul kernel.
//  STATUT : SQUELETTE (corps des kernels = TODO ; lanceurs + garde-fous écrits).
//
//  Gain attendu : suppression de l'écriture puis relecture de S (2 × N² floats de trafic
//  global, ×3 passes du softmax naïf). Coût : plus de registres / shared memory par bloc
//  → occupation plus faible. À mesurer avec Nsight Compute (registers/thread, achieved occupancy).
// =============================================================================
#include <cstdio>

#include "attention/cuda/v5_fused.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kRowsImplemented = false;
constexpr bool kOnlineImplemented = false;
}  // namespace

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 5.1) — v5_fused_rows_kernel   (1 bloc = 1 ligne i = blockIdx.x)
//   extern __shared__ float smem[];  float* p = smem;  float* red = smem + N;   // red : blockDim.x floats
//   a) Scores : for (j = tid; j < N; j += blockDim.x) { acc = Σ_k Q[i*D+k]*K[j*D+k]; p[j] = acc*scale; }
//      (Q[i][:] peut être préchargée en shared/registres : elle est relue N fois.)
//   b) __syncthreads(); m = réduction max de p[] ; exp + somme (réductions comme à l'étape 4)
//   c) normaliser p[j] /= sum ; __syncthreads();
//   d) Sortie : for (c = tid; c < D; c += blockDim.x) { acc = Σ_j p[j]*V[j*D+c]; O[i*D+c] = acc; }
//   Limite : (N + blockDim.x)*4 octets ≤ shared memory dispo (48 KiB par défaut → N ≲ 12 000 ;
//   davantage avec cudaFuncSetAttribute, fait dans le lanceur). Au-delà → Status::Unsupported.
//   Écrire ici les réductions de bloc de façon autonome (ne pas dépendre de v4 : fichiers séparés).
// -----------------------------------------------------------------------------
__global__ void v5_fused_rows_kernel(const float* Q, const float* K, const float* V, float* O,
                                     int N, int D, float scale) {
    (void)Q; (void)K; (void)V; (void)O; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 5.2) — v5_fused_online_kernel<TILE>   (1 bloc = TILE lignes de Q)
//   État par ligne de Q gérée : m (max courant, init -INF), l (somme courante, init 0), acc[D] (init 0)
//   Pour chaque tuile de TILE clés j0 = 0, TILE, 2*TILE, ... :
//     1. s[r][c] = scale * Q[r]·K[j0+c]   (tuile TILE×TILE de scores, en shared memory ; gardes j0+c < N)
//     2. m_new = max(m, max_c s[r][c]) ;   corr = expf(m - m_new)
//        p[r][c] = expf(s[r][c] - m_new)   (0 si hors bornes)
//        l = l*corr + Σ_c p[r][c] ;   acc[:] = acc[:]*corr + Σ_c p[r][c] * V[j0+c][:] ;  m = m_new
//   Fin : O[r][:] = acc[:] / l.
//   Point clé à comprendre et expliquer dans le rapport : pourquoi cette récurrence donne EXACTEMENT
//   le même résultat que le softmax en 3 passes (rescaling par exp(m_ancien - m_nouveau)).
//   Mémoire : voir lanceur (acc[TILE][D] + tuile de scores + m,l). Si D est grand, accumuler par
//   blocs de colonnes de D.
// -----------------------------------------------------------------------------
template <int TILE>
__global__ void v5_fused_online_kernel(const float* Q, const float* K, const float* V, float* O,
                                       int N, int D, float scale) {
    (void)Q; (void)K; (void)V; (void)O; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

Status v5_rows_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                      const LaunchConfig& cfg, cudaStream_t s) {
    const size_t smem_bytes = (static_cast<size_t>(d.seq_len) + cfg.threads) * sizeof(float);

    int dev = 0;
    ATTN_CUDA_CHECK(cudaGetDevice(&dev));
    int optin = 0;
    ATTN_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    if (smem_bytes > static_cast<size_t>(optin)) {
        std::fprintf(stderr, "[v5_fused_rows] N=%d exige %zu octets de shared memory (max %d)\n",
                     d.seq_len, smem_bytes, optin);
        return Status::Unsupported;
    }
    if (smem_bytes > 48 * 1024) {
        ATTN_CUDA_CHECK(cudaFuncSetAttribute(v5_fused_rows_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem_bytes)));
    }
    v5_fused_rows_kernel<<<d.seq_len, cfg.threads, smem_bytes, s>>>(
        ws.Q.get(), ws.K.get(), ws.V.get(), ws.O.get(), d.seq_len, d.head_dim, d.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

template <int T>
static Status launch_online_t(const cuda::DeviceWorkspace& ws, const AttentionDims& d, cudaStream_t s) {
    // Estimation de départ : acc[T][D] + tuile de scores T×T + m[T] + l[T]. À ajuster selon votre design.
    const size_t smem_bytes =
        (static_cast<size_t>(T) * d.head_dim + static_cast<size_t>(T) * T + 2 * T) * sizeof(float);
    if (smem_bytes > 48 * 1024) return Status::Unsupported;  // TODO : opt-in comme pour v5_rows si besoin

    dim3 block(T, T), grid((d.seq_len + T - 1) / T);
    v5_fused_online_kernel<T><<<grid, block, smem_bytes, s>>>(
        ws.Q.get(), ws.K.get(), ws.V.get(), ws.O.get(), d.seq_len, d.head_dim, d.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v5_online_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                        const LaunchConfig& cfg, cudaStream_t s) {
    switch (cfg.tile) {
        case 8: return launch_online_t<8>(ws, d, s);
        case 16: return launch_online_t<16>(ws, d, s);
        case 32: return launch_online_t<32>(ws, d, s);
        default: return Status::InvalidArgument;
    }
}

Status attention_cuda_v5_fused_rows(const float* Q, const float* K, const float* V, float* O,
                                    const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kRowsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = false;  // la matrice S n'existe jamais en mémoire globale
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v5_rows_launch, t);
}

Status attention_cuda_v5_fused_online(const float* Q, const float* K, const float* V, float* O,
                                      const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kOnlineImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = false;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v5_online_launch, t);
}

}  // namespace attn
