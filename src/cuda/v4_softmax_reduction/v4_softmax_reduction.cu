// =============================================================================
//  v4_softmax_reduction.cu — ÉTAPE 4 : réductions parallèles pour le softmax.
//  STATUT : SQUELETTE (kernel + helpers de réduction = TODO).
//  Pipeline : v3_launch_scores  →  v4_softmax_block_kernel  →  v3_launch_pv
//
//  DÉVELOPPEMENT EN PARALLÈLE : tant que les kernels de v3 ne sont pas fusionnés dans main,
//  configurer avec cmake -DATTN_V4_USE_V1_MATMUL=ON : v4 utilisera les produits
//  matriciels de v1 (une fois ceux-ci implémentés). Retirer ce drapeau dès que v3 est prête.
// =============================================================================
#include "attention/cuda/v1_baseline.cuh"
#include "attention/cuda/v3_shared_tiled.cuh"
#include "attention/cuda/v4_softmax_reduction.cuh"
#include "attention/cuda_attention.h"

namespace attn {

namespace {
constexpr bool kKernelsImplemented = false;

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 4.1) — réduction MAX sur le bloc
//   Entrée : v = valeur du thread ; smem = tableau de blockDim.x floats en shared memory.
//   Sortie : le max de TOUS les threads du bloc, renvoyé à TOUS les threads.
//   Version 1 (arbre en shared memory) :
//       smem[tid] = v; __syncthreads();
//       for (s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid+s]);
//                                                 __syncthreads(); }
//       float r = smem[0]; __syncthreads(); return r;   // 2e sync : smem sera réutilisé
//   Contraintes : blockDim.x puissance de 2 (garanti par LaunchConfig::is_valid) ; l'accès
//   smem[tid+s] avec s décroissant évite les bank conflicts (« sequential addressing »).
//   Version 2 (à comparer) : __shfl_down_sync/xor par warp, puis une réduction inter-warps
//   via 32 floats de shared memory → moins de __syncthreads().
//   Les threads sans élément doivent apporter l'élément NEUTRE (-INFINITY pour max).
// -----------------------------------------------------------------------------
__device__ float block_reduce_max(float v, float* smem) {
    (void)smem;
    ATTN_KERNEL_TODO();
    return v;
}

// TODO(ÉTAPE 4.2) — réduction SOMME sur le bloc (même structure ; élément neutre = 0.f).
//   Piège : la somme flottante n'est pas associative → l'ordre des additions change le résultat
//   à ~1e-7 près ; c'est pourquoi les tests utilisent une tolérance (voir verify.h).
__device__ float block_reduce_sum(float v, float* smem) {
    (void)smem;
    ATTN_KERNEL_TODO();
    return v;
}
}  // namespace

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 4.3) — v4_softmax_block_kernel   (1 bloc = 1 ligne ; row = blockIdx.x ; N quelconque)
//   extern __shared__ float smem[];            // blockDim.x floats
//   float* row_ptr = S + (size_t)row * N;
//   1. local_max = -INFINITY ; for (j = tid; j < N; j += blockDim.x) local_max = fmaxf(local_max, row_ptr[j]);
//      m = block_reduce_max(local_max, smem);
//   2. local_sum = 0 ; for (j = tid; j < N; j += blockDim.x) { e = expf(row_ptr[j] - m);
//                                                              row_ptr[j] = e; local_sum += e; }
//      sum = block_reduce_sum(local_sum, smem);
//   3. for (j = tid; j < N; j += blockDim.x) row_ptr[j] /= sum;     (ou * (1.f/sum))
//   Gestion de N non multiple de blockDim.x : la boucle à pas blockDim.x couvre toute la ligne ;
//   N < blockDim.x : certains threads n'ont aucun élément → ils fournissent l'élément neutre
//   MAIS doivent quand même atteindre tous les __syncthreads() (aucun « return » anticipé !).
//   Optionnel : garder les e dans des registres / shared pour éviter la 3e lecture globale.
// -----------------------------------------------------------------------------
__global__ void v4_softmax_block_kernel(float* S, int N) {
    (void)S; (void)N;
    ATTN_KERNEL_TODO();
}

Status v4_launch(const cuda::DeviceWorkspace& ws, const AttentionDims& d,
                 const LaunchConfig& cfg, cudaStream_t s) {
#ifdef ATTN_V4_USE_V1_MATMUL
    ATTN_TRY(v1_launch_scores(ws, d, s));
#else
    ATTN_TRY(v3_launch_scores(ws, d, cfg, s));
#endif

    const size_t smem_bytes = static_cast<size_t>(cfg.threads) * sizeof(float);
    v4_softmax_block_kernel<<<d.seq_len, cfg.threads, smem_bytes, s>>>(ws.S.get(), d.seq_len);
    ATTN_CUDA_CHECK(cudaGetLastError());

#ifdef ATTN_V4_USE_V1_MATMUL
    return v1_launch_pv(ws, d, s);
#else
    return v3_launch_pv(ws, d, cfg, s);
#endif
}

Status attention_cuda_v4_softmax_reduction(const float* Q, const float* K, const float* V, float* O,
                                           const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    ATTN_TRY(validate_args(Q, K, V, O, dims, cfg));
    if (!kKernelsImplemented) return Status::NotImplemented;
    cuda::RunOptions opt;
    opt.need_scores = true;
    return cuda::run_attention_on_device(Q, K, V, O, dims, cfg, opt, v4_launch, t);
}

}  // namespace attn
