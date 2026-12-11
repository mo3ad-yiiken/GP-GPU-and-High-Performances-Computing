# 4. Réductions parallèles (étape 4) et fusion de kernels (étape 5)

## 4.1 Réduction parallèle en arbre

Réduire `n` valeurs (max ou somme) : chaque thread combine d'abord ses éléments en série (boucle à pas `blockDim.x`),
puis les `blockDim.x` résultats partiels sont combinés en `log2(blockDim.x)` étapes.

```
smem[tid] = partiel;  __syncthreads();
for (s = blockDim.x/2; s > 0; s >>= 1) {
    if (tid < s) smem[tid] = op(smem[tid], smem[tid + s]);
    __syncthreads();                       // dans la boucle, hors du if
}
résultat = smem[0];  __syncthreads();      // avant de réutiliser smem
```

Points techniques :
- **Élément neutre** : `-INFINITY` pour `max`, `0.f` pour `+`. Les threads sans donnée (ligne plus courte que le bloc)
  l'apportent → aucune condition spéciale dans l'arbre.
- **Adressage séquentiel** (`tid + s`, `s` décroissant) : pas de bank conflict ; l'adressage « entrelacé » (`2·s·tid`)
  en provoque et laisse des warps divergents.
- **Divergence** : quand `s < 32`, seul un warp travaille ; on peut finir par `__shfl_down_sync` (version 2 à comparer).
- **Version warp-shuffle** : réduction intra-warp par `__shfl_xor_sync(0xffffffff, v, off)` (off = 16, 8, 4, 2, 1), un
  float par warp écrit en shared memory (`blockDim.x/32` valeurs), un second warp réduit ces valeurs → ~2 `__syncthreads()` au lieu de `log2(blockDim)`.
- **Non-associativité FP32** : l'ordre des additions change les derniers bits. Le résultat GPU diffère donc du CPU à
  ~1e-7 relatif ; d'où les tolérances configurables (`ATTN_ATOL`, `ATTN_RTOL`). Ne jamais comparer en `==`.
- **N non multiple de `blockDim.x`** : boucle `for (j = tid; j < N; j += blockDim.x)`. Vérifier `N < blockDim.x`
  (ex. `N = 7`, `blockDim = 256`) et `N = blockDim.x ± 1`.

## 4.2 Softmax 1 bloc / ligne

```
phase 1 : m   = reduce_max_j  S[i][j]
phase 2 : e_j = exp(S[i][j] − m) ;  l = reduce_sum_j e_j
phase 3 : S[i][j] = e_j / l
```
Comparer avec v1 (1 thread/ligne, parallélisme `N`) et v2 (1 warp/ligne). Hypothèse à tester : v4 gagne quand `N`
est grand (beaucoup de travail par ligne) et perd quand `N` est petit (surcoût des barrières, blocs presque vides).

## 4.3 Fusion de kernels

**Pourquoi** : la version à 3 kernels écrit S (`N²` floats), la relit 3× pour le softmax naïf, l'écrit 2× et la relit
pour `P·V`. Fusionner garde ces valeurs dans les registres / la shared memory.

| | 3 kernels (v1–v4) | fusion (v5) |
|---|---|---|
| Trafic global sur S | ≈ `7·N²` floats | 0 |
| Mémoire GPU pour S | `4·N²` octets | 0 (N grand devient possible) |
| Lancements de kernels | 3 (+latence de lancement) | 1 |
| Registres / shared mem par bloc | faible | **élevé** → occupation ↓ |
| Parallélisme | `N²` threads pour S | souvent `N` blocs seulement (v5_rows) |
| Complexité du code | faible | élevée |

### v5_fused_rows
1 bloc/ligne, ligne de scores en shared (`N·4` octets). Simple, mais : (a) N limité à ≈ 12 000 (48 KiB) ou ≈ 25 000
(avec ≈ 100 KiB en opt-in ; la valeur dépend du GPU) ; (b) seulement `N` blocs : sous-utilise un grand GPU quand N est petit ; (c) chaque bloc
relit **tout K et V** depuis la mémoire globale → le trafic `N²·D` sur K/V reste (et passe par L2).

### v5_fused_online
Tuiles de clés + récurrence du softmax en ligne (§1.4 de `01_attention_math.md`) : S n'existe jamais, N est
illimité. C'est le principe de FlashAttention.

### Ce qu'il faut mesurer pour la comparaison (étape 5/6)
- temps kernels, GFLOP/s, speedup vs `cuda_v4` à `N ∈ {256 … 4096}` ;
- registres/thread, shared mem/bloc, occupation atteinte (Nsight Compute) ;
- octets lus/écrits en DRAM (`dram__bytes_read.sum`, `dram__bytes_write.sum`) : la preuve chiffrée de la réduction de trafic ;
- discussion du compromis : la fusion gagne-t-elle quand N est petit ? quand D est grand ?
