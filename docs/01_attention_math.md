# 1. Mathématiques de l'attention Transformer

## 1.1 Définition (une séquence, une tête, FP32)

Soit une séquence de `N` tokens et une dimension de tête `D` (`head_dim`). On dispose de trois matrices
row-major `N × D` : `Q` (queries), `K` (keys), `V` (values).

```
S = (Q · Kᵀ) / √D        S : N × N        S[i][j] = (Σ_k Q[i][k]·K[j][k]) / √D
P = softmax_ligne(S)     P : N × N        P[i][j] = exp(S[i][j]) / Σ_j' exp(S[i][j'])
O = P · V                O : N × D        O[i][c] = Σ_j P[i][j]·V[j][c]
```

Chaque ligne `i` de `O` est une moyenne pondérée des lignes de `V`, les poids étant la similarité
(produit scalaire) entre la query `i` et chaque key `j`.

**Pourquoi diviser par √D ?** Si les composantes de `Q` et `K` sont de variance 1, le produit scalaire de
deux vecteurs de dimension `D` a une variance `D`. Sans normalisation, les scores grandissent avec `D`, le
softmax sature (une probabilité ≈ 1, les autres ≈ 0) et les gradients disparaissent.

## 1.2 Softmax numériquement stable

`exp(x)` déborde en FP32 dès `x > ≈ 88.7`. On exploite l'invariance du softmax par translation :

```
softmax(x)_j = exp(x_j − m) / Σ_j' exp(x_j' − m)     avec  m = max_j x_j
```

Tous les exposants sont alors ≤ 0, donc `exp ∈ ]0, 1]` et la somme est ≥ 1 (le terme du max vaut 1) : ni débordement
ni division par zéro. **Toute implémentation de ce projet doit soustraire le max** (CPU et GPU). Le test
`cpu_softmax_rows_sum_to_one_and_are_stable` (scores dans [−100, 100]) détecte l'oubli.

Le softmax « en 3 passes » par ligne : (1) max, (2) `exp(x − m)` et somme, (3) division.

## 1.3 Coûts de calcul et de mémoire

| Étape | FLOPs | Mémoire globale lue/écrite (si S est matérialisée) |
|---|---|---|
| `S = Q·Kᵀ/√D` | `2·N²·D` | lit `2·N·D`, écrit `N²` |
| softmax | ≈ `5·N²` (max, sub, exp, add, div) | 3 lectures + 2 écritures de `N²` (version naïve en 3 passes) |
| `O = P·V` | `2·N²·D` | lit `N²` + `N·D`, écrit `N·D` |

- **FLOPs utilisés dans le projet** : `4·N²·D + 5·N²` (voir `AttentionDims::flops()`). Cette convention est
  fixée une fois pour toutes afin que les GFLOP/s soient comparables entre versions et entre équipes ; une
  version fusionnée ne « gagne » pas de FLOPs, elle gagne du *temps* donc des GFLOP/s.
- **Mémoire de S** : `4·N²` octets. `N = 4096` → 64 MiB ; `N = 16384` → 1 GiB. La matrice S domine très vite le
  trafic mémoire : à `D = 64`, l'intensité arithmétique du softmax est très faible → **le softmax est limité par la
  bande passante**, pas par le calcul. C'est la motivation des étapes 4 et 5.
- Trafic estimé sur S pour la baseline (3 kernels) : ≈ `7·N²` floats (1 écriture + 5 accès softmax + 1 lecture).
  Une version fusionnée ne produit aucun trafic sur S. (Estimation à confronter aux compteurs Nsight.)

## 1.4 Softmax « en ligne » (online softmax)

Pour fusionner sans stocker une ligne entière de `S`, on traite les clés par tuiles en maintenant, pour une ligne `i` :
`m` (max courant), `l` (somme courante des `exp(s − m)`), `acc` (sortie partielle `Σ exp(s − m)·V`).

Lorsqu'une nouvelle tuile fournit les scores `s_1..s_b` :

```
m_new = max(m, max_t s_t)
corr  = exp(m − m_new)                       // rescale ce qui a déjà été accumulé
p_t   = exp(s_t − m_new)
l     = l·corr + Σ_t p_t
acc   = acc·corr + Σ_t p_t · V[j_t][:]
m     = m_new
```
En fin de ligne : `O[i][:] = acc / l`. Le résultat est **mathématiquement identique** au softmax en 3 passes
(on a simplement factorisé `exp(m_ancien − m_final)` en cours de route). Expliquer cette récurrence est un
attendu du rapport (étape 5).

## 1.5 Extensions prévues (hors périmètre actuel)

- **Multi-head** : `H` têtes indépendantes → `H` problèmes `N × D/H` ; ajouter une dimension de grille.
  Les champs `AttentionDims::heads` / `batch` sont déjà réservés (validés à 1 pour l'instant).
- **Batching** : dimension `B` supplémentaire (même principe).
- **Masque causal** : `S[i][j] = −∞` pour `j > i` avant le softmax (attention : une ligne entièrement masquée).
- **FP16 / Tensor Cores** : hors sujet ici, mais l'interface par pointeurs `float*` devra être généralisée.
