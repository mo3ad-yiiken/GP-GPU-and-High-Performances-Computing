# 3. Optimisations mémoire GPU

## 3.1 Hiérarchie mémoire (à connaître pour le rapport)

| Mémoire | Portée | Latence approx. | Remarque |
|---|---|---|---|
| Registres | thread | ~1 cycle | trop utilisés → *register spilling* + baisse d'occupation |
| Shared memory | bloc | ~20–30 cycles | 32 banques de 4 octets ; gérée explicitement |
| Cache L1/L2 | SM / GPU | 30–300 cycles | automatique |
| Mémoire globale (VRAM) | GPU | 400–800 cycles | bande passante = goulot de la plupart des kernels d'attention |

## 3.2 Coalescence des accès globaux

Les 32 threads d'un warp exécutent la même instruction de chargement simultanément. Si leurs adresses tombent dans
un petit nombre de segments de 32/128 octets, le matériel fusionne les requêtes en **peu de transactions** (idéal :
32 threads × 4 octets = 128 octets contigus = 1 transaction). Sinon, jusqu'à 32 transactions.

Règle : **`threadIdx.x` doit varier le long de la dimension contiguë** (la colonne en row-major).

Application à ce projet :

| Accès | Adresse pour le thread `tx` (col = `bx·bdx + tx`) | Coalescé ? |
|---|---|---|
| `K[col*D + k]` (v1, scores) | `col·D + k` → pas de `D` floats | **non** |
| `Kt[k*N + col]` (v2) | `k·N + col` → pas de 1 float | **oui** |
| `Q[row*D + k]` | identique pour tout le warp (même `row`) | broadcast, 1 transaction |
| `V[j*D + col]`, `O[row*D + col]` | pas de 1 float | **oui** |
| softmax 1 thread/ligne (v1) : `S[row*N + j]` | `row·N` → pas de `N` floats | **non** |
| softmax 1 warp/ligne (v2) : `S[row*N + lane + 32t]` | pas de 1 float | **oui** |

Mesure : Nsight Compute, métrique `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` (efficacité des
chargements) ou « Global Load Efficiency ».

## 3.3 Tiling et shared memory

Le produit `S = Q·Kᵀ` relit chaque ligne de `Q` `N` fois et chaque ligne de `K` `N` fois : **réutilisation** `N`.
Sans tiling, chaque thread relit tout depuis la mémoire globale. Avec des tuiles `T×T` :

1. le bloc charge une tuile de `Q` et une tuile de `K` en shared memory (chaque élément lu **une fois** par bloc) ;
2. les `T×T` threads réutilisent chaque élément de la tuile `T` fois ;
3. le trafic global est divisé par ≈ `T` (8, 16 ou 32 selon la tuile).

Structure d'une boucle de tiling (pour `S`, tuiles le long de `D`) :

```
for t in 0 .. ceil(D/T)-1:
    charger Qs, Ks         (avec garde : 0.f si hors matrice)
    __syncthreads()        // (A) toutes les données sont arrivées
    accumuler sur k < T
    __syncthreads()        // (B) personne n'écrase la tuile avant que tous aient fini
```

### `__syncthreads()` : règles
- C'est une **barrière de bloc** : aucun thread ne passe tant que tous les threads du bloc ne l'ont pas atteinte, et
  les écritures en shared memory d'avant la barrière sont visibles après.
- **Tous** les threads du bloc doivent l'exécuter. Un `return` précoce ou un `if (row < N) { ... __syncthreads(); }`
  provoque un comportement indéfini (blocage ou résultats faux). Gérer les bords **en remplissant avec 0**, pas en sortant.
- Sans barrière (A) : course lecture-avant-écriture. Sans (B) : on écrase la tuile en cours d'utilisation.
- Entre warps seulement : à l'intérieur d'un warp, les `__shfl_*_sync` n'ont pas besoin de `__syncthreads()`.

### Dimensions non multiples de la tuile
`N`, `D` quelconques : (1) grille en `ceil(N/T)` ; (2) chargement gardé (`x < N ? x : 0.f`) ; (3) écriture gardée.
Les tests couvrent `N ∈ {1, 7, 17, 31, 33, 100, 257}` et `D ∈ {1, 5, 17, 33, 64}` exprès.

### Choix de la taille de tuile
| TILE | threads/bloc | shared (2 tuiles FP32) | remarque |
|---|---|---|---|
| 8 | 64 | 512 o | petit : peu de réutilisation (×8), beaucoup de blocs |
| 16 | 256 | 2 KiB | compromis classique |
| 32 | 1024 | 8 KiB | réutilisation ×32 mais 1024 threads/bloc = limite max ; occupation et registres sous pression |

À comparer sur N = 1024 et 2048 (campagne B). Ne pas supposer : **mesurer**.

## 3.4 Bank conflicts

La shared memory est découpée en **32 banques** de 4 octets : le mot d'adresse `a` (en mots) est dans la banque
`a mod 32`. Un warp est servi en **un seul cycle** si ses 32 accès visent 32 banques différentes — ou le même mot
(broadcast). Si `k` threads visent des mots **différents** d'une même banque : **conflit `k`-way** → `k` cycles.

Dans le noyau de scores, le thread `(tx, ty)` lit `Ks[tx][k]` (adresse `tx·T + k`, `k` fixé dans le warp) :

| TILE | adresse mod 32 pour `tx = 0..T−1` | conflit (non paddé) | avec padding `T+1` |
|---|---|---|---|
| 8 | `{k, k+8, k+16, k+24}` répétés | 2-way | aucun |
| 16 | `{k, k+16}` répétés | 8-way | aucun |
| 32 | toujours `k` | **32-way** | aucun |

(Les threads de `ty` différents lisent la même adresse pour un `tx` donné → broadcast, pas de conflit supplémentaire.)
Avec `[T][T+1]`, l'adresse devient `tx·(T+1) + k` ; comme `T+1` est impair pour T pair, et donc premier avec 32,
les `T` valeurs de `tx` tombent dans des banques toutes différentes.

**À vérifier expérimentalement** (ne pas se contenter de la théorie) avec Nsight Compute :
`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` pour `v3_shared_tiled` vs `v3_shared_padded`, pour chaque `TILE`.
Pour `Ps[ty][k]` et `Vs[k][tx]` (noyau P·V), s'attendre à aucun conflit : à confirmer.

## 3.5 Réduire les accès globaux : récapitulatif

| Technique | Trafic global évité | Version |
|---|---|---|
| Coalescence | transactions inutiles (même volume utile) | v2 |
| Tiling | relectures de Q/K, P/V (÷ ≈ T) | v3 |
| Softmax par ligne en registres/shared | 2 passes de lecture/écriture de S | v4 |
| Fusion de kernels | écriture + relecture de S (≈ 7·N² floats) | v5 |

## 3.6 Occupation et registres

L'occupation (warps actifs / warps max par SM) est limitée par les registres/thread, la shared memory/bloc et les
threads/bloc. Une occupation plus haute masque mieux la latence mémoire, mais n'est pas un objectif en soi
(un kernel avec de bons accès et peu d'occupation peut gagner). Relever par version : `launch__registers_per_thread`,
`sm__warps_active.avg.pct_of_peak_sustained_active`, shared memory/bloc (`nvcc --resource-usage` ou `-Xptxas -v`).
