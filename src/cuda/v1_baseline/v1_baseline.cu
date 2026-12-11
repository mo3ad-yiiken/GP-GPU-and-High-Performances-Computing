// =============================================================================
//  v1_baseline.cu — ÉTAPE 2 : CUDA baseline, 3 kernels, aucune optimisation.
//  STATUT : SQUELETTE. Lancement + orchestration écrits ; corps des kernels = TODO.
//  Passer kKernelsImplemented à true UNE FOIS les 3 kernels implémentés.
// =============================================================================
#include "attention/cuda/v1_baseline.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kKernelsImplemented = false;
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 2.1) — v1_scores_kernel
//   Mapping : row = blockIdx.y*blockDim.y + threadIdx.y ; col = blockIdx.x*blockDim.x + threadIdx.x
//   Garde : if (row >= N || col >= N) return;   (N non multiple de la taille de bloc !)
//   Calcul : acc = Σ_{k<D} Q[row*D+k] * K[col*D+k] ; S[row*N+col] = acc * scale
//   À observer / documenter : les threads d'un warp (col consécutifs) lisent K[col*D+k] avec un
//   pas de D floats → accès NON coalescés sur K. Mesurer l'impact (Nsight : gld_efficiency).
// -----------------------------------------------------------------------------
__global__ void v1_scores_kernel(const float* Q, const float* K, float* S, int N, int D, float scale) {
    (void)Q; (void)K; (void)S; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 2.2) — v1_softmax_kernel  (1 thread = 1 ligne, tout en mémoire globale)
//   row = blockIdx.x*blockDim.x + threadIdx.x ; if (row >= N) return;
//   Passe 1 : m = max_j S[row*N+j]      Passe 2 : S = expf(S - m), sum += S
//   Passe 3 : S /= sum
//   Volontairement inefficace (3 passes, parallélisme = N threads seulement, lectures non
//   coalescées entre threads) : c'est la référence que l'étape 4 doit battre.
// -----------------------------------------------------------------------------
__global__ void v1_softmax_kernel(float* S, int N) {
    (void)S; (void)N;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 2.3) — v1_pv_kernel
//   row = blockIdx.y*blockDim.y + threadIdx.y ; col = blockIdx.x*blockDim.x + threadIdx.x
//   Garde : if (row >= N || col >= D) return;
//   O[row*D+col] = Σ_{j<N} P[row*N+j] * V[j*D+col]
//   Ici les accès à V sont coalescés (col consécutifs) et P[row*N+j] est un broadcast.
// -----------------------------------------------------------------------------
__global__ void v1_pv_kernel(const float* P, const float* V, float* O, int N, int D) {
    (void)P; (void)V; (void)O; (void)N; (void)D;
    ATTN_KERNEL_TODO();
}

Status v1_launch_scores(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream) {
    const int N = dims.seq_len, D = dims.head_dim;
    const dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    v1_scores_kernel<<<grid, block, 0, stream>>>(ws.Q.get(), ws.K.get(), ws.S.get(), N, D, dims.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v1_launch_softmax(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream) {
    const int N = dims.seq_len;
    const int sb = 128;
    v1_softmax_kernel<<<(N + sb - 1) / sb, sb, 0, stream>>>(ws.S.get(), N);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v1_launch_pv(const cuda::DeviceWorkspace& ws, const AttentionDims& dims, cudaStream_t stream) {
    const int N = dims.seq_len, D = dims.head_dim;
    const dim3 block(16, 16);
    dim3 grid((D + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    v1_pv_kernel<<<grid, block, 0, stream>>>(ws.S.get(), ws.V.get(), ws.O.get(), N, D);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v1_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& dims,
                 const LaunchConfig& cfg, cudaStream_t stream) {
    (void)cfg;  // la baseline utilise des blocs 16×16 fixes (cfg.tile ignoré)
    ATTN_TRY(v1_launch_scores(ws, dims, stream));
    ATTN_TRY(v1_launch_softmax(ws, dims, stream));
    return v1_launch_pv(ws, dims, stream);
}

Status attention_cuda_v1_baseline(const float* Q, const float* K, const float* V, float* O,
                                  const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kKernelsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = true;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v1_launch, t);
}

}  // namespace attn
