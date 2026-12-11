# 2. Implémentations CPU et CUDA

Toutes les implémentations partagent la même signature (`attn::AttentionFn`, voir `docs/07_api_reference.md`) et sont
déclarées dans le **registre** (`src/common/registry.cpp`). Tests et benchmarks les découvrent automatiquement.

| Nom (CSV / CLI) | Étape | Fichier | Idée | Paramètres utilisés |
|---|---|---|---|---|
| `cpu_seq` | 1 | `src/cpu/attention_cpu.cpp` | référence séquentielle | – |
| `cpu_omp` | 1 | idem | mêmes boucles + `#pragma omp parallel for` | `OMP_NUM_THREADS` |
| `cuda_v1_baseline` | 2 | `src/cuda/v1_baseline/` | 3 kernels naïfs, tout en mémoire globale | – |
| `cuda_v2_coalesced` | 3a | `src/cuda/v2_coalesced/` | Kᵀ pré-transposée, softmax 1 warp/ligne | threads |
| `cuda_v3_shared_tiled` | 3b | `src/cuda/v3_shared_tiled/` | tiling en shared memory | tile, threads |
| `cuda_v3_shared_padded` | 3c | `src/cuda/v3_shared_padded/` | idem + padding `[T][T+1]` | tile, threads |
| `cuda_v4_softmax_reduction` | 4 | `src/cuda/v4_softmax_reduction/` | softmax 1 bloc/ligne par réductions | tile, threads |
| `cuda_v5_fused_rows` | 5a | `src/cuda/v5_fused/` | 1 bloc/ligne, scores en shared memory, 1 seul kernel | threads |
| `cuda_v5_fused_online` | 5b | idem | online softmax par tuiles (type FlashAttention) | tile, threads |

**Règle d'or : chaque version vit dans son propre dossier et n'est jamais modifiée pour « devenir » la suivante.**
On copie, on modifie la copie, et on garde l'ancienne pour pouvoir mesurer le gain (étape 6).

## 2.1 Architecture d'une version CUDA

```
attention_cuda_vX(Q,K,V,O,dims,cfg,timings)        // fonction publique (pointeurs HÔTE)
  ├─ validate_args(...)                            // dims, pointeurs, cfg
  ├─ if (!kKernelsImplemented) return NotImplemented   // garde-fou tant que c'est un squelette
  └─ cuda::run_attention_on_device(..., opt, vX_launch, timings)     // src/cuda/cuda_runner.cu
        ├─ cudaMalloc  Q K V O (+ S, + Kt selon RunOptions)          → alloc_ms
        ├─ cudaMemcpy H→D                                            → h2d_ms   (CUDA Events)
        ├─ vX_launch(ws, dims, cfg, stream)  ← SEULE partie propre à la version   → kernel_ms
        ├─ cudaMemcpy D→H                                            → d2h_ms
        └─ cudaFree (destructeurs RAII)                              → total_ms (horloge murale)
```

Un membre de l'équipe qui travaille sur une version ne modifie que : `include/attention/cuda/vX.cuh`,
`src/cuda/vX/*.cu` et (si besoin) sa ligne du registre.

### Passer un squelette à « implémenté »
1. Réaliser les `TODO(ÉTAPE …)` des kernels et **supprimer** `ATTN_KERNEL_TODO();` (il fait un `__trap()` volontaire).
2. Passer `kKernelsImplemented` (ou `kRowsImplemented`…) à `true`.
3. `ctest -R test_cuda_attention --output-on-failure` : les tests de la version passent de SKIP à PASS/FAIL.
4. `bench_attention --list` doit afficher `READY` ; relancer les benchmarks.

## 2.2 Détail des versions

### cpu_seq / cpu_omp (étape 1)
Trois fonctions à écrire : `cpu_compute_scores`, `cpu_softmax_rows`, `cpu_apply_values` (TODO détaillés dans le code).
L'orchestrateur (allocation de S, enchaînement, chronométrage) est déjà fourni. Piège classique OpenMP :
chaque ligne `i` est indépendante, donc `parallel for` sur `i` sans `reduction` ; ne pas paralléliser la boucle
interne sur `k` avec une écriture partagée.

### cuda_v1_baseline (étape 2)
`v1_scores_kernel` (grille 2D, 1 thread = 1 score), `v1_softmax_kernel` (1 thread = 1 ligne, 3 passes en mémoire
globale), `v1_pv_kernel`. Aucune optimisation : c'est la référence GPU. Les accès à `K[col*D+k]` ne sont pas
coalescés (pas de `D` floats entre threads voisins).

### cuda_v2_coalesced (étape 3a)
On transpose `K` une fois (`Kt[D×N]`) pour que les threads voisins lisent des adresses voisines ; le softmax passe à
« 1 warp par ligne » avec réductions par `__shfl_xor_sync`. Aucune shared memory : on isole l'effet de la coalescence.

### cuda_v3_shared_tiled / cuda_v3_shared_padded (étapes 3b, 3c)
Produits matriciels tuilés (`TILE ∈ {8,16,32}`, gabarit C++). Chaque bloc charge des tuiles de `Q`/`K` (ou `P`/`V`) en
shared memory, synchronise (`__syncthreads()`), accumule, resynchronise. La variante *padded* déclare `[TILE][TILE+1]`.
Voir `docs/03_memory_optimizations.md` pour l'analyse des bank conflicts.

### cuda_v4_softmax_reduction (étape 4)
1 bloc = 1 ligne ; max puis somme par réductions en arbre. Réutilise les lanceurs de produits de v3
(`v3_launch_scores`, `v3_launch_pv`) — ou ceux de v1 avec `-DATTN_V4_USE_V1_MATMUL=ON` pendant le développement
parallèle. Voir `docs/04_reductions_and_fusion.md`.

### cuda_v5_fused_rows / cuda_v5_fused_online (étape 5)
Un seul kernel, aucune matrice S en mémoire globale (`RunOptions::need_scores = false`).
`fused_rows` : la ligne de scores (N floats) tient en shared memory → N limité (`Status::Unsupported` au-delà).
`fused_online` : récurrence du softmax en ligne, N quelconque. Voir `docs/04_reductions_and_fusion.md`.

## 2.3 Choix de conception à connaître

- **API en pointeurs hôte** pour toutes les versions : une même fonction de test/benchmark compare CPU et GPU.
  Conséquence : `total_ms` GPU contient allocations et transferts ; `kernel_ms` n'en contient pas. Les deux sont
  rapportés (étape 6).
- **Mémoire hôte paginable** (`std::vector`) : les transferts sont plus lents qu'avec de la mémoire épinglée
  (`cudaMallocHost`). Extension possible, à documenter si elle est faite (elle modifie `h2d_ms`/`d2h_ms`).
- **Stream par défaut** : simple et suffisant pour mesurer des kernels séquentiels.
- **Pas d'exceptions dans le chemin GPU** : tout renvoie un `Status` ; les erreurs CUDA sont journalisées sur stderr
  avec fichier:ligne.
