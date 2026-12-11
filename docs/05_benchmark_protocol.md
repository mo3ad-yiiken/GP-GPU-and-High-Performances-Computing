# 5. Protocole expérimental de benchmark (étape 6)

Objectif : des mesures **reproductibles, comparables et honnêtes**. Un résultat qui ne respecte pas ce protocole ne
figure pas dans le rapport. Le format reprend celui des TP (`matrix_add` / `bench.sh` / `plot.py`).

## 5.1 Ce qui est mesuré (colonnes du CSV)

`kernel,backend,step,n,d,block,threads,warmup,reps,status,ms_total,ms_mean,ms_std,ms_min,ms_kernel,ms_alloc,ms_h2d,ms_d2h,gflops,gflops_kernel,pct_peak_gflops,speedup,check,max_abs_err,max_rel_err`
Le fichier commence par une ligne `# gpu=<nom>,peak_gflops=<..>,bandwidth_gbs=<..>` lue par `plot.py`.

| Colonne | Définition | Outil |
|---|---|---|
| `ms_total` | appel complet vu de l'hôte : alloc + H2D + kernels + D2H + free (**médiane**) | horloge murale |
| `ms_kernel` | uniquement le(s) kernel(s) (CPU : = `ms_total`) | **CUDA Events** autour du lancement |
| `ms_alloc`, `ms_h2d`, `ms_d2h` | allocation, transferts | horloge murale / CUDA Events |
| `gflops`, `gflops_kernel` | `AttentionDims::flops()` ÷ temps total / ÷ temps kernel | calcul (§5.3) |
| `pct_peak_gflops` | `gflops_kernel` ÷ pic FP32 du GPU (`device_query`) | calcul |
| `speedup` | `ms_total(cpu_seq) / ms_total(kernel)` pour le même `(n, d)` | calcul |
| `check` | `PASSED` / `FAILED` (écart à l'oracle double précision) / `UNCHECKED` (n > `--check-max-n`) | `compare_arrays` |

Deux speedups à distinguer dans le rapport : *de bout en bout* (avec transferts, ce que voit l'utilisateur) et
*kernels seuls* (qualité des kernels). Différence avec `matrix_add` du TP : le TP mesure `ms_kernel` en moyennant R
lancements sur des données déjà résidentes ; ici chaque répétition refait alloc → H2D → kernels → D2H et on rapporte la
**médiane** des temps de kernel par CUDA Events (plus robuste sur un GPU partagé `shard`).

## 5.2 Procédure (implémentée par `bench_attention`)

1. **Données** : `Q, K, V` uniformes dans [−1, 1), graine fixe (`--seed`, défaut 1234, xorshift32 → identique partout).
2. **Warm-up** non mesuré : `-w` (GPU, 5) / `--cpu-warmup` (CPU, 1) — contexte CUDA, caches, montée en fréquence.
3. **Répétitions** : `-r` (GPU, 20) / `--cpu-reps` (CPU, 3). Statistiques : médiane (utilisée pour comparer), moyenne, écart-type, min.
4. **Vérification** après les mesures contre l'oracle (`n ≤ --check-max-n`, défaut 2048). Une ligne `FAILED` **invalide**
   ses temps (le programme retourne 1, comme `matrix_add`). Un kernel rapide mais faux n'a aucune valeur.
5. **Squelettes** : détectés (`ImplState::Skeleton`) et ignorés avec un message sur stderr. Aucune ligne inventée.

## 5.3 Convention GFLOP/s
`FLOPs = 4·N²·D + 5·N²`, identique pour toutes les versions (une version fusionnée ne fait pas moins de FLOPs utiles ;
elle va plus vite). `GFLOP/s = FLOPs / (ms × 10⁶)`. À comparer au pic de `device_query`. À D = 64 le calcul est surtout
limité par la mémoire : ne pas s'attendre à approcher le pic FP32.

## 5.4 Campagnes (`scripts/bench.sh`)

| Campagne | Commande | Question |
|---|---|---|
| A — échelle | `bench.sh -s "128 256 512 1024 2048 4096" -b 16 -t 256` | CPU vs GPU, croisement, impact de chaque version |
| B — tuiles / threads | `bench.sh -s "1024 2048" -b "8 16 32" -t "64 128 256 512"` | meilleure configuration par version |
| C — dimension de tête | `for d in 32 64 128: bench.sh -s 1024 -d $d` | sensibilité à D |

## 5.5 Règles pour des mesures fiables
- Build **Release** (`-O3`). Machine au repos ; sur le cluster, le GPU est partagé (`shard`) : **répéter** toute mesure suspecte.
- Joindre `device_query` (GPU, driver, CUDA) et `OMP_NUM_THREADS` à chaque campagne.
- Relancer 2–3 fois : les médianes doivent varier de < 5 %. Écart-type > 10 % de la médiane → augmenter `-r`.
- Ne jamais comparer le `ms_total` d'un GPU au `ms_kernel` d'un autre. Toute affirmation du rapport est appuyée par un chiffre.

## 5.6 Analyse

```bash
python3 scripts/summarize_results.py results/<team>.csv --n 1024      # tableau Markdown
python3 scripts/plot.py results/<team>.csv                            # figures (liste dans l'en-tête de plot.py)
scripts/profile_nsight.sh build cuda_v3_shared_tiled 1024 16          # compteurs matériels
```

## 5.7 Prédire avant de mesurer : trafic mémoire et temps minimal
`bench_attention --predict -n 1024,4096 -d 64` affiche, pour chaque N, le trafic global minimal et le temps minimal à la
bande passante pic (modèle de la `Predict` Q2.4 du rapport) :

| Pipeline | Trafic global (floats) |
|---|---|
| 3 kernels, softmax naïf | `4·N·D + 7·N²` (scores : lit Q,K écrit S ; softmax : 3 lectures + 2 écritures de S ; P·V : lit S,V écrit O) |
| fusionné idéal | `4·N·D` (lit Q,K,V, écrit O ; S jamais matérialisée) |

`t_min = octets / bande passante pic`. Un kernel qui s'en approche est limité par la mémoire ; l'écart mesure ce qui reste
à gagner (relectures de tuiles, conflits, latence de lancement). Le modèle ignore les relectures de K et V par les blocs :
c'est une borne **inférieure**, pas une prédiction exacte.
