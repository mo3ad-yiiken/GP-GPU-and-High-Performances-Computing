// =============================================================================
//  v3_shared_tiled.cu — ÉTAPE 3b : shared memory + tiling.
//  STATUT : SQUELETTE (corps des kernels = TODO ; lancement et dispatch écrits).
// =============================================================================
#include "attention/cuda/v3_shared_tiled.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kKernelsImplemented = false;
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3b.1) — v3_scores_tiled_kernel<TILE>   S = scale · Q·Kᵀ par tuiles
//   Shared : __shared__ float Qs[TILE][TILE]; __shared__ float Ks[TILE][TILE];
//   row = blockIdx.y*TILE + threadIdx.y ; col = blockIdx.x*TILE + threadIdx.x
//   Boucle sur t = 0 .. ceil(D/TILE)-1 (tuiles le long de la dimension D) :
//     Qs[ty][tx] = (row < N && t*TILE+tx < D) ? Q[row*D + t*TILE+tx] : 0.f;
//     key_row    = blockIdx.x*TILE + ty    // ATTENTION : c'est la ligne de K chargée par ce thread
//     Ks[ty][tx] = (key_row < N && t*TILE+tx < D) ? K[key_row*D + t*TILE+tx] : 0.f;  (coalescé le long de d)
//     __syncthreads();                       // toutes les données sont chargées avant le calcul
//     for k<TILE : acc += Qs[ty][k] * Ks[tx][k];   // Ks[tx][k] : pas de TILE mots entre threads
//     __syncthreads();                       // ne pas écraser la tuile avant que tous aient fini
//   Écriture : if (row < N && col < N) S[row*N+col] = acc*scale;
//   Les __syncthreads() doivent être atteints par TOUS les threads du bloc (ne pas les placer
//   derrière un « return » ou un « if » de bord : remplir avec 0 à la place).
//   À ANALYSER : Ks[tx][k] avec TILE=32 → 32 threads d'un warp (tx différents) accèdent à des
//   adresses espacées de 32 mots = MÊME banque → conflit 32-way. C'est la motivation de v3_shared_padded.
// -----------------------------------------------------------------------------
template <int TILE>
__global__ void v3_scores_tiled_kernel(const float* Q, const float* K, float* S, int N, int D, float scale) {
    (void)Q; (void)K; (void)S; (void)N; (void)D; (void)scale;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3b.2) — v3_pv_tiled_kernel<TILE>   O = P·V par tuiles (réduction sur j)
//   Shared : Ps[TILE][TILE], Vs[TILE][TILE]
//   row = blockIdx.y*TILE + ty ; col = blockIdx.x*TILE + tx   (col < D)
//   Boucle t sur ceil(N/TILE) tuiles :
//     Ps[ty][tx] = (row < N && t*TILE+tx < N) ? P[row*N + t*TILE+tx] : 0.f;
//     Vs[ty][tx] = (t*TILE+ty < N && col < D) ? V[(t*TILE+ty)*D + col] : 0.f;
//     __syncthreads(); acc += Σ_k Ps[ty][k]*Vs[k][tx]; __syncthreads();
//   Écriture gardée : if (row < N && col < D) O[row*D+col] = acc;
//   Ici Vs[k][tx] : threads consécutifs → banques consécutives, pas de conflit.
// -----------------------------------------------------------------------------
template <int TILE>
__global__ void v3_pv_tiled_kernel(const float* P, const float* V, float* O, int N, int D) {
    (void)P; (void)V; (void)O; (void)N; (void)D;
    ATTN_KERNEL_TODO();
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 3b.3) — v3_softmax_kernel (1 warp = 1 ligne)
//   Même principe que v2_softmax_warp_kernel (les versions restent séparées pour pouvoir
//   les comparer ; recopier/adapter le code, ne pas partager le kernel entre fichiers).
// -----------------------------------------------------------------------------
__global__ void v3_softmax_kernel(float* S, int N) {
    (void)S; (void)N;
    ATTN_KERNEL_TODO();
}

// --------------------------- lanceurs (écrits, à relire) --------------------------
template <int T>
static Status launch_scores_t(const cuda::DeviceWorkspace& ws, const AttentionDims& d, cudaStream_t s) {
    const int N = d.seq_len;
    dim3 block(T, T), grid((N + T - 1) / T, (N + T - 1) / T);
    v3_scores_tiled_kernel<T><<<grid, block, 0, s>>>(ws.Q.get(), ws.K.get(), ws.S.get(), N, d.head_dim, d.scale());
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

template <int T>
static Status launch_pv_t(const cuda::DeviceWorkspace& ws, const AttentionDims& d, cudaStream_t s) {
    const int N = d.seq_len, D = d.head_dim;
    dim3 block(T, T), grid((D + T - 1) / T, (N + T - 1) / T);
    v3_pv_tiled_kernel<T><<<grid, block, 0, s>>>(ws.S.get(), ws.V.get(), ws.O.get(), N, D);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v3_launch_scores(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                        const LaunchConfig& cfg, cudaStream_t s) {
    switch (cfg.tile) {
        case 8: return launch_scores_t<8>(ws, d, s);
        case 16: return launch_scores_t<16>(ws, d, s);
        case 32: return launch_scores_t<32>(ws, d, s);
        default: return Status::InvalidArgument;
    }
}

Status v3_launch_softmax(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                         const LaunchConfig& cfg, cudaStream_t s) {
    const int warps = cfg.threads / 32;
    v3_softmax_kernel<<<(d.seq_len + warps - 1) / warps, cfg.threads, 0, s>>>(ws.S.get(), d.seq_len);
    ATTN_CUDA_CHECK(cudaGetLastError());
    return Status::Ok;
}

Status v3_launch_pv(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                    const LaunchConfig& cfg, cudaStream_t s) {
    switch (cfg.tile) {
        case 8: return launch_pv_t<8>(ws, d, s);
        case 16: return launch_pv_t<16>(ws, d, s);
        case 32: return launch_pv_t<32>(ws, d, s);
        default: return Status::InvalidArgument;
    }
}

Status v3_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                 const LaunchConfig& cfg, cudaStream_t s) {
    ATTN_TRY(v3_launch_scores(ws, d, cfg, s));
    ATTN_TRY(v3_launch_softmax(ws, d, cfg, s));
    return v3_launch_pv(ws, d, cfg, s);
}

Status attention_cuda_v3_shared_tiled(const float* Q, const float* K, const float* V, float* O,
                                      const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kKernelsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = true;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v3_launch, t);
}

}  // namespace attn
