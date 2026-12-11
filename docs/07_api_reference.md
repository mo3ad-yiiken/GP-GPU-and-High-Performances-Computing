# 7. Référence des interfaces et fonctions importantes

Tout est dans le namespace `attn`. Les interfaces marquées **STABLE** ne changent pas sans accord de l'équipe.

## 7.1 Types communs — `include/attention/common.h` (STABLE)

| Élément | Rôle |
|---|---|
| `enum class Status` | `Ok, NotImplemented, InvalidArgument, Unsupported, OutOfMemory, CudaError, NoDevice, NotCompiled` ; `to_string(Status)` |
| `AttentionDims{seq_len, head_dim, heads=1, batch=1}` | dimensions ; `qkv_elems()`, `scores_elems()`, `scale()`, `flops()`, `is_valid()` |
| `LaunchConfig{tile=16, threads=256}` | paramètres GPU ; `tile ∈ {8,16,32}`, `threads` puissance de 2 dans [32,1024] |
| `Timings{total_ms, alloc_ms, h2d_ms, kernel_ms, d2h_ms}` | décomposition des temps |
| `AttentionFn` | `Status(const float* Q,K,V, float* O, const AttentionDims&, const LaunchConfig&, Timings*)` — **pointeurs hôte**, row-major |
| `validate_args(...)` | pointeurs non nuls + `dims` + `cfg` valides → `Ok` ou `InvalidArgument` |

Conventions : matrices **row-major** ; `Q,K,V,O` en `[N×D]` ; `S/P` en `[N×N]` ; indices de grande taille en `size_t`.

## 7.2 Données et vérification

| Fichier | API |
|---|---|
| `matrix.h` | `Matrix(rows, cols, init)`, `data()`, `operator()(r,c)`, `fill()`, `fill_random(seed, lo, hi)` ; `XorShift32` (RNG déterministe) |
| `verify.h` | `Tolerance{atol=1e-5, rtol=1e-4}`, `Tolerance::from_env()` (`ATTN_ATOL`, `ATTN_RTOL`) ; `compare_arrays(got, ref, n, tol) → CompareResult{ok, num_bad, num_nonfinite, max_abs_err, max_rel_err, first_bad}` |
| `reference.h` | `reference_attention(Q,K,V,O,dims)` : **oracle** double précision (tests/bench uniquement) |
| `timer.h` | `WallTimer` |
| `registry.h` | `all_implementations()`, `find_implementation(name)`, `probe_implementation(impl) → ImplState{Ready, Skeleton, NotCompiled, NoDevice, Error}` |

Critère de comparaison : `|got − ref| ≤ atol + rtol·|ref|` (comme `numpy.allclose`) ; un NaN/Inf dans `got` est toujours une erreur.

## 7.3 CPU — `cpu_attention.h`

```cpp
bool   cpu_openmp_available();
Status cpu_compute_scores(const float* Q, const float* K, float* S, const AttentionDims&, CpuExec);   // TODO 1.1
Status cpu_softmax_rows  (float* S, const AttentionDims&, CpuExec);                                   // TODO 1.2 (en place)
Status cpu_apply_values  (const float* P, const float* V, float* O, const AttentionDims&, CpuExec);   // TODO 1.3
Status attention_cpu_seq(...AttentionFn...);   Status attention_cpu_omp(...AttentionFn...);           // orchestrateurs (fournis)
```

## 7.4 GPU — API hôte (`cuda_attention.h`, C++ pur)

`attention_cuda_v1_baseline`, `…_v2_coalesced`, `…_v3_shared_tiled`, `…_v3_shared_padded`, `…_v4_softmax_reduction`,
`…_v5_fused_rows`, `…_v5_fused_online` (toutes de signature `AttentionFn`) ; `cuda_is_compiled()` ;
`cuda_query_device(device, CudaDeviceInfo*)` (renseigne aussi `peak_gflops`, `bandwidth_gbs`, `cores_per_sm`, comme `device_info.h` du TP).

## 7.5 GPU — infrastructure (`.cuh`, nvcc uniquement)

| Élément | Rôle |
|---|---|
| `CUDA_CHECK(call)`, `CUDA_CHECK_KERNEL()` | style des TP (`cuda_check.h`) : affichent `fichier:ligne` puis **arrêtent** le programme. Pour les programmes autonomes (`device_query`) |
| `ATTN_CUDA_CHECK(call)` | exécute un appel CUDA ; en cas d'erreur journalise `fichier:ligne` et **retourne** un `Status` (bibliothèque : les tests peuvent vérifier les erreurs) |
| `ATTN_TRY(expr)` | propage un `Status` non-Ok |
| `ATTN_KERNEL_TODO()` | `__trap()` dans un kernel squelette — **à supprimer** en implémentant |
| `cuda::DeviceBuffer` | buffer FP32 RAII : `allocate(n)`, `get()` |
| `cuda::CudaEvent` | événement RAII : `create/record`, `elapsed_ms(a, b)` |
| `cuda::DeviceWorkspace{Q,K,V,O,S,Kt}` | buffers device passés aux lanceurs |
| `cuda::RunOptions{need_scores, need_kt}` | quels buffers auxiliaires allouer |
| `cuda::LaunchFn` | `Status(const DeviceWorkspace&, const AttentionDims&, const LaunchConfig&, cudaStream_t)` : **ce qu'écrit chaque version** |
| `cuda::run_attention_on_device(...)` | alloc → H2D → `LaunchFn` → D2H → free, avec chronométrage |

## 7.6 Kernels (signatures)

```cpp
// v1
__global__ void v1_scores_kernel (const float* Q, const float* K, float* S, int N, int D, float scale);
__global__ void v1_softmax_kernel(float* S, int N);
__global__ void v1_pv_kernel     (const float* P, const float* V, float* O, int N, int D);
// v2
__global__ void v2_transpose_kernel   (const float* K, float* Kt, int N, int D);
__global__ void v2_scores_kernel      (const float* Q, const float* Kt, float* S, int N, int D, float scale);
__global__ void v2_softmax_warp_kernel(float* S, int N);
__global__ void v2_pv_kernel          (const float* P, const float* V, float* O, int N, int D);
// v3 / v3p (gabarit TILE ∈ {8,16,32})
template<int TILE> __global__ void v3_scores_tiled_kernel(const float* Q, const float* K, float* S, int N, int D, float scale);
template<int TILE> __global__ void v3_pv_tiled_kernel    (const float* P, const float* V, float* O, int N, int D);
__global__ void v3_softmax_kernel(float* S, int N);          // v3p_* : mêmes signatures
// v4
__global__ void v4_softmax_block_kernel(float* S, int N);    // 1 bloc / ligne, shared dynamique = blockDim.x floats
// v5
__global__ void v5_fused_rows_kernel(const float* Q, const float* K, const float* V, float* O, int N, int D, float scale);
template<int TILE> __global__ void v5_fused_online_kernel(const float* Q, const float* K, const float* V, float* O, int N, int D, float scale);
```

Lanceurs de stage exportés pour le développement parallèle : `v1_launch_{scores,softmax,pv}`, `v3_launch_{scores,softmax,pv}`.

## 7.7 Programmes en ligne de commande

| Programme | Rôle |
|---|---|
| `device_query` | identité du GPU, pics FP32 et bande passante, limites de blocs/grilles, N max de `fused_rows` |
| `bench_attention` | `--list`, `--predict`, `--header`, `-k -n -d -b -t -r -w -o --csv --no-check` (voir `--help`) |
| `test_common`, `test_reference_oracle`, `test_cpu_attention`, `test_cuda_attention` | tests (code 0 / 1 / 77) |

## 7.8 Codes de sortie et variables d'environnement

| Élément | Signification |
|---|---|
| exit 0 / 1 / 77 d'un test | tout OK (au moins un PASS) / au moins un FAIL / tout SKIP (CTest : « Skipped ») |
| `ATTN_ATOL`, `ATTN_RTOL` | tolérances des tests et du benchmark |
| `OMP_NUM_THREADS` | threads de `cpu_omp` |
| `CUDACXX` | chemin de `nvcc` si non détecté par CMake |
