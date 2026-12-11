# État d'avancement (à tenir à jour à chaque PR)

Légende : ✅ fonctionnel et testé · 🟡 écrit mais non compilé/non testé faute d'`nvcc` · 🔲 squelette (TODO)

## Infrastructure
| Élément | État | Remarque |
|---|---|---|
| Types communs, Matrix, RNG, tolérances, oracle, registre | ✅ | `test_common`, `test_reference_oracle` |
| Parseur `args.hxx`, `bench_attention` (`--list/--predict/--header/--csv`), scripts, `plot.py` | ✅ | testés avec un CPU implémenté sur une copie jetable |
| CMake (mode CPU, `ATTN_ENABLE_CUDA=OFF/AUTO/ON`) | ✅ | `ON` sans `nvcc` → erreur explicite |
| CMake (mode CUDA), `device_query.cu` | 🟡 | à compiler sur machine NVIDIA |
| `cuda_runner.cu`, `cuda_utils.cuh`, `cuda_device.cu` (alloc, copies, CUDA Events, pics) | 🟡 | vérification syntaxique approchée seulement |

## Implémentations
| Nom | Étape | État | Tests | Auteur |
|---|---|---|---|---|
| cpu_seq / cpu_omp | 1 | 🔲 3 TODO (`attention_cpu.cpp`) | `test_cpu_attention` : Skipped | |
| cuda_v1_baseline | 2 | 🔲 kernels (lanceurs 🟡) | `test_cuda_attention` | |
| cuda_v2_coalesced | 3a | 🔲 | idem | |
| cuda_v3_shared_tiled | 3b | 🔲 | idem | |
| cuda_v3_shared_padded | 3c | 🔲 | idem | |
| cuda_v4_softmax_reduction | 4 | 🔲 | idem | |
| cuda_v5_fused_rows | 5a | 🔲 | idem | |
| cuda_v5_fused_online | 5b | 🔲 | idem | |

`./build/bench_attention --list` donne l'état **réel** (détecté en exécutant chaque implémentation).
