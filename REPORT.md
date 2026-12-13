# Rapport — GPU Acceleration and Memory Optimization of Transformer Attention Using CUDA

Équipe : ...      Membres : ...      Dépôt : ...

Pour chaque question marquée **Predict**, écrivez votre prédiction *avant* de lancer la mesure, puis gardez-la même
si elle était fausse : expliquer l'écart est la partie intéressante. Les tableaux se remplissent avec
`scripts/summarize_results.py` ; les figures viennent de `scripts/plot.py` (dossier `results/<team>_figs/`).

## Partie 0 — Votre GPU

- Q0.1 Carte d'identité (sortie de `device_query`) :

  | | |
  |---|---|
  | Nom, compute capability | |
  | Multiprocesseurs (SM) | |
  | Cœurs FP32 (total) | |
  | Pic FP32 (GFLOP/s) | |
  | Mémoire globale (GiB) | |
  | Bande passante pic (GB/s) | |
  | Warp size | |
  | Threads max par bloc / par SM | |
  | Mémoire partagée par bloc (défaut / opt-in) | |
  | Registres par bloc | |

- Q0.2 Nombre maximal de threads résidents sur tout le GPU en même temps : La Quadro RTX 6000 possède 72 SM, chacun pouvant accueillir au maximum 1024 threads résidents. Le nombre maximal de threads résidents est donc de 72 × 1024 = 73 728 threads, soit 2304 warps.
- Q0.3 **Predict** — Sur ce GPU, l'attention à D = 64 est-elle limitée par le calcul ou par la mémoire ? Calculez le
  rapport pic FP32 / bande passante (FLOP/octet) et comparez-le à l'intensité arithmétique de chaque étape
  (`docs/01_attention_math.md` §1.3). 
-**Réponse:**Le seuil du modèle Roofline est donné par le rapport entre le pic FP32 et la bande passante mémoire :

I_seuil = 14930 / 624 = 23.93 FLOP/octet.

D'après le modèle de trafic mémoire de la section 1.3, pour D = 64 :

- Scores QKᵀ : I = 32N / (N + 128).
- Softmax : I = 5N² / (20N²) = 0.25 FLOP/octet.
- Produit PV : I = 32N / (N + 128).

Pour N = 1024, les deux produits matriciels ont une intensité arithmétique théorique de 28.44 FLOP/octet. Ils sont donc potentiellement compute-bound si la réutilisation des données est optimale. En revanche, le softmax est clairement memory-bound.

Nous prédisons que la version naïve de l'attention sera principalement limitée par les accès à la mémoire globale, notamment à cause de la matérialisation de la matrice intermédiaire de taille N² et du manque de réutilisation des données. Les optimisations par tiling, shared memory et fusion de kernels devraient réduire cette limitation.

## Partie 1 — CPU baseline (étape 1)

- Q1.1 Pourquoi soustraire le maximum avant `exp` ? Que donne le test `cpu_softmax_rows_sum_to_one_and_are_stable`
  si on l'oublie ? ...
- Q1.2 Dans `cpu_apply_values`, comparez les ordres de boucles `i,j,c` et `i,c,j` (temps mesurés, N = 1024). Quel est
  l'analogue GPU de ce phénomène ?

  Produit P·V seul, 1 thread, D = 64, g++ 13.3 `-O3`, Intel i7-8650U (WSL2), médiane de 15 répétitions
  (deux exécutions) :

  | N | `i,j,c` (ms) | `i,c,j` (ms) | rapport |
  |---|---|---|---|
  | 256 | 0,9 | 3,8 | ≈ 4 |
  | 1024 | 13,5 – 14,6 | 65 – 77 | 4,5 – 5,7 |
  | 2048 | 54 – 56 | 392 – 403 | ≈ 7 |

  Les deux ordres font le même nombre d'opérations ; seul l'accès à V change.
  - `i,j,c` lit `V[j][:]` en continu : les 16 floats de chaque ligne de cache (64 octets) servent, et la boucle interne
    se vectorise.
  - `i,c,j` lit `V[j*D+c]` avec un pas de D floats (256 octets) : chaque lecture touche une autre ligne de cache, dont un
    seul float sur 16 sert avant de passer à la suivante. À N = 1024, V occupe 256 Kio et ne tient pas dans le cache L1
    (32 Kio). De plus, la boucle interne est une somme de floats, que g++ ne vectorise pas sans `-ffast-math`.

  Sans vectorisation (`-fno-tree-vectorize`), `i,c,j` reste 2,6 à 3,5 fois plus lent à N = 1024 : l'écart vient donc à la
  fois de la vectorisation et des accès mémoire.

  L'analogue GPU est la **coalescence** : si les 32 threads d'un warp lisent des adresses voisines, leurs lectures tiennent
  dans une seule ligne de 128 octets ; avec un pas de D = 64 floats, il faut 32 lignes différentes. Une différence : sur CPU
  c'est un même thread qui doit lire des adresses consécutives dans le temps, sur GPU ce sont des threads voisins au même
  instant. C'est ce que corrige `cuda_v2_coalesced` (étape 3).
- Q1.3 **Predict** — Speedup de `cpu_omp` sur `cpu_seq` avec 4 threads à N = 1024 : ... Mesuré : ... Pourquoi l'écart ?
- **Checkpoint.** `ctest -R test_cpu_attention` : 7 PASS, 0 FAIL, 0 Skipped.

## Partie 2 — CUDA baseline (étape 2)

- Q2.1 Combien de blocs, de threads et de warps lancent `v1_scores_kernel`, `v1_softmax_kernel` et `v1_pv_kernel` pour
  N = 1024, D = 64 ? Quelle fraction du GPU est occupée par le softmax ? ...
- Q2.2 Quel est le rôle des gardes `if (row >= N || col >= N)` ? Retirez-les et lancez `compute-sanitizer` avec
  `-n 1000` : que rapporte-t-il ? ...
- Q2.3 Pourquoi `cudaEventSynchronize` avant `cudaEventElapsedTime` ? Quelle différence entre `ms_kernel` et `ms_total` ? ...
- Q2.4 **Predict** — Octets échangés avec la mémoire globale et temps minimal du pipeline 3 kernels à N = 4096, D = 64
  (voir `bench_attention --predict`) : ... ms. Même question pour un kernel fusionné idéal : ... ms.
- Q2.5 Mesuré (`-n 4096`) : `ms_kernel` = ... ; fraction de la bande passante pic = ... ; quel kernel domine ? ...
- Q2.6 À partir de quel N le GPU bat-il le CPU (a) kernels seuls, (b) avec allocation et transferts ? Conclusion sur
  l'intérêt d'envoyer un petit problème au GPU : ...
- **Checkpoint.** `cuda_v1_baseline` est `PASSED` pour tous les N de `bench.sh`.

## Partie 3 — Optimisations mémoire (étape 3)

- Q3.1 Dans `v1_scores_kernel`, quelle distance en mémoire sépare les éléments de K lus par deux threads consécutifs
  d'un warp ? Dans `v2_scores_kernel` ? ...
- Q3.2 **Predict** — Gain de `cuda_v2_coalesced` sur `cuda_v1_baseline` (kernels) à N = 2048 : ... Mesuré : ... Efficacité
  des chargements globaux (Nsight) avant/après : ... Le coût de la transposition de K est-il amorti ? ...
- Q3.3 Gain du tiling (`cuda_v3_shared_tiled`) pour TILE = 8, 16, 32 (N = 2048) :

  | TILE | threads/bloc | shared/bloc | ms_kernel | GFLOP/s | % du pic |
  |---|---|---|---|---|---|
  | 8 | | | | | |
  | 16 | | | | | |
  | 32 | | | | | |

  Quelle tuile est la meilleure, et pourquoi (réutilisation, occupation, registres) ? ...
- Q3.4 **Predict** — Degré de conflit de banques de `Ks[tx][k]` pour TILE = 8, 16, 32 (`docs/03_memory_optimizations.md`
  §3.4) : ... Mesuré (compteur Nsight `...shared_op_ld`) sans/avec padding : ... Le gain de `cuda_v3_shared_padded` est-il
  celui attendu ? Sinon, pourquoi ? ...
- Q3.5 Pourquoi un `__syncthreads()` est-il nécessaire des deux côtés de la boucle de calcul ? Que se passe-t-il s'il est
  placé dans un `if (row < N)` ? ...
- **Checkpoint.** v2, v3, v3p `PASSED` pour N ∈ {1, 7, 17, 31, 33, 100, 257} (dimensions non multiples des tuiles).

## Partie 4 — Réductions parallèles (étape 4)

- Q4.1 Pourquoi le résultat GPU du softmax diffère-t-il légèrement du CPU même s'il est correct ? Quelle tolérance
  utilisez-vous et pourquoi ? ...
- Q4.2 Comment gérez-vous `N < blockDim.x` et `N` non multiple de `blockDim.x` ? Quels `__syncthreads()` sont indispensables ? ...
- Q4.3 **Predict** — Pour quelles valeurs de N `cuda_v4_softmax_reduction` bat-il le softmax de v3 ? Mesuré
  (N = 128 … 4096, temps du kernel de softmax seul) : ... Influence de `--threads` (64 … 512) : ...
- Q4.4 Réduction en arbre vs `__shfl_xor_sync` : temps et nombre de barrières. ...

## Partie 5 — Fusion de kernels (étape 5)

- Q5.1 **Predict** — Trafic DRAM évité par la fusion à N = 4096 (modèle : `bench_attention --predict`) : ... MiB.
  Mesuré (`dram__bytes_read.sum` + `dram__bytes_write.sum`, Nsight) : ...
- Q5.2 Registres/thread, mémoire partagée/bloc et occupation atteinte de v4 vs v5 (`-Xptxas -v` / Nsight) :

  | version | registres/thread | shared/bloc | occupation | ms_kernel |
  |---|---|---|---|---|
  | v4_softmax_reduction | | | | |
  | v5_fused_rows | | | | |
  | v5_fused_online | | | | |

- Q5.3 À partir de quel N `cuda_v5_fused_rows` n'est-il plus utilisable sur votre GPU (`Status::Unsupported`) ? Cela
  correspond-il à la valeur affichée par `device_query` ? ...
- Q5.4 Expliquez pourquoi la récurrence de l'online softmax donne exactement le même résultat que le softmax en 3 passes. ...
- Q5.5 La fusion gagne-t-elle toujours ? Pour quels (N, D) perd-elle, et pourquoi ? ...

## Partie 6 — Synthèse des performances

Tableau récapitulatif (`summarize_results.py`, N = ...) :

| kernel | n | block | threads | ms_total | ms_kernel | gflops | % pic | speedup | check |
|---|---|---|---|---|---|---|---|---|---|

![temps](results/<team>_figs/time_vs_n.png) ![impact](results/<team>_figs/optimization_impact.png)

- Q6.1 Impact de chaque optimisation (gain cumulatif vs v1) : ...
- Q6.2 Speedup CPU/GPU de bout en bout et kernels seuls ; contribution des transferts : ...
- Q6.3 Quel est le goulot d'étranglement final (calcul, bande passante, latence, lancement) ? Preuve chiffrée : ...
- Q6.4 Menaces à la validité (GPU partagé `shard`, un seul GPU, FP32, mémoire hôte paginable...) : ...

## Organisation de l'équipe
Répartition réelle du travail, difficultés, branches/PR : ...

## Bilan
Un paragraphe : qu'est-ce qui vous a le plus surpris dans ce projet ?
