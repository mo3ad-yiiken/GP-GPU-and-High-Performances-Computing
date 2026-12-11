# 8. Organisation GitHub et travail à trois (PROPOSITION — à discuter)

La répartition détaillée sera discutée ensuite ; voici une base de travail pensée pour **minimiser les conflits Git**.

## 8.1 Principe : un propriétaire par dossier

Chaque version vit dans son propre dossier et son propre fichier `.cuh`. Deux personnes ne modifient jamais le même fichier,
sauf les fichiers « partagés » listés en §8.4.

| Partie | Étapes | Propriétaire de | Dépend de |
|---|---|---|---|
| **A — Fondations & mesure** | 1 (CPU), 2 (v1), 6 (bench, scripts, rapport) | `src/cpu/`, `src/cuda/v1_baseline/`, `benchmarks/`, `scripts/`, `REPORT.md`, CI | — |
| **B — Mémoire** | 3 (v2 coalesced, v3 tiled, v3 padded) | `src/cuda/v2_coalesced/`, `v3_shared_tiled/`, `v3_shared_padded/`, parties 3 du rapport | v1 pour comparer (pas pour coder) |
| **C — Réductions & fusion** | 4 (v4), 5 (v5 rows, v5 online) | `src/cuda/v4_softmax_reduction/`, `v5_fused/`, parties 4–5 du rapport | v3 (lanceurs), ou v1 via `-DATTN_V4_USE_V1_MATMUL=ON` |

Équilibre : A a le plus de « glue » (CPU + harnais + analyse), B et C le plus d'optimisation CUDA. Échangez si besoin ;
l'important est qu'**un dossier = une personne**.

## 8.2 Interfaces stables (ne pas casser sans accord de l'équipe)
`include/attention/common.h` (`Status`, `AttentionDims`, `LaunchConfig`, `Timings`, `AttentionFn`), `cuda_runner.cuh`
(`LaunchFn`, `DeviceWorkspace`, `RunOptions`), `registry.h`, et les signatures de `cuda_attention.h` / `cpu_attention.h`.
Si un besoin de changement apparaît : ouvrir une issue, décider à trois, modifier dans **une PR dédiée**, puis rebaser.

Cas particulier : la v4 réutilise `v3_launch_scores`/`v3_launch_pv` (partie B). Pour que C ne soit pas bloquée, configurer avec
`-DATTN_V4_USE_V1_MATMUL=ON` (v4 utilise alors les produits de v1, partie A) puis retirer ce drapeau quand v3 est fusionnée.

## 8.3 Branches et flux
```
main                      toujours compilable ; ctest sans FAIL ; protégée (PR + 1 relecture)
 ├─ feature/cpu-baseline          (A)  attention_cpu.cpp
 ├─ feature/cuda-v1-baseline      (A)
 ├─ feature/bench-harness         (A)  bench.sh, plot.py, REPORT.md
 ├─ feature/mem-v2-coalesced      (B)
 ├─ feature/mem-v3-shared-tiled   (B)
 ├─ feature/mem-v3-padded         (B)
 ├─ feature/reduce-v4-softmax     (C)
 ├─ feature/fusion-v5-rows        (C)
 ├─ feature/fusion-v5-online      (C)
 └─ docs/report-<partie>          rapport, une branche par partie
```
Conventions : branches courtes (≤ 2–3 jours) ; **une version = une PR** ; messages de commit `v3: tile 16 coalesced loads` ;
`git pull --rebase origin main` avant de pousser ; squash-merge.

## 8.4 Fichiers partagés (modifications en petites PR séparées)
`CMakeLists.txt` (ajout d'une source par version : déjà fait), `src/common/registry.cpp` (une ligne par version : déjà fait),
`README.md`, `docs/STATUS.md`. Leur modification doit être **rare, petite, et annoncée**.

## 8.5 Critères d'acceptation d'une PR « version »
1. `cmake --build` sans warning nouveau ; `ctest` : aucun `FAIL`.
2. Le TODO est supprimé, `ATTN_KERNEL_TODO();` retiré, `kKernelsImplemented = true`.
3. `bench_attention -k <version> -n 1,7,33,257,1024` : `check = PASSED`, y compris N non multiples des tuiles.
4. `compute-sanitizer ./build/test_cuda_attention` sans erreur.
5. Une ligne de plus dans `docs/STATUS.md` et la section correspondante de `REPORT.md` (prédiction écrite **avant** la mesure).

## 8.6 Intégration continue
`.github/workflows/ci.yml` compile la partie CPU et exécute `ctest` sur chaque PR (les runners GitHub n'ont pas de GPU : la partie CUDA
est validée sur le cluster / une machine NVIDIA avant chaque fusion). Ajouter un job « self-hosted » GPU si une machine est disponible.
