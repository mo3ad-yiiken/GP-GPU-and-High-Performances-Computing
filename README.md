# GPU Acceleration and Memory Optimization of Transformer Attention Using CUDA

Projet de GPU Computing (équipe de 3). On implémente puis on optimise le mécanisme d'attention d'un Transformer
(`O = softmax(Q·Kᵀ/√D)·V`, une séquence, une tête, FP32) en C++/CUDA, et on **mesure** chaque optimisation.
Ce dépôt est un **squelette fonctionnel** : l'infrastructure (tests, benchmarks, scripts, orchestration GPU) est
écrite et testée ; les parties à réaliser par l'équipe sont des `TODO` numérotés. Format et conventions repris des TP
du cours (Lab 1) : programmes avec `--help`/`--csv`, `CUDA_CHECK`, pics théoriques du GPU, `REPORT.md` à questions.

> **État actuel : voir [`docs/STATUS.md`](docs/STATUS.md).** Aucune implémentation d'attention n'est encore faite :
> `bench_attention --list` les affiche `SKELETON`, et les tests numériques sont `Skipped` (ce n'est **pas** un succès).

## Organisation

```
include/attention/   interfaces STABLES (common.h, cpu_attention.h, cuda_attention.h, registry.h, ...)
include/attention/cuda/   déclarations des kernels, un .cuh par version
include/args.hxx     parseur d'arguments (Taywee/args, MIT) — le même que dans les TP
src/common/          matrice, comparaison FP32, oracle double précision, registre        (fonctionnel)
src/cpu/             Étape 1 : attention_cpu.cpp                                          (3 TODO)
src/cuda/            cuda_runner.cu (alloc/H2D/D2H/chronométrage), device_query.cu        (non compilé ici)
src/cuda/v1_baseline … v5_fused/   Étapes 2 à 5, un dossier par version                  (TODO kernels)
src/cuda_stub/       remplace src/cuda/ quand CUDA est absent
tests/               tests CTest (PASS / FAIL / Skipped)
benchmarks/          bench_attention.cpp (Étape 6)
scripts/             build.sh  bench.sh  run.sbatch  plot.py  summarize_results.py  profile_nsight.sh
docs/                01 maths, 02 implémentations, 03 mémoire, 04 réductions & fusion, 05 protocole, 07 API, 08 équipe
REPORT.md            votre rapport : à remplir au fur et à mesure (questions numérotées, encadrés Predict)
```

| Étape | Contenu | Fichiers à éditer |
|---|---|---|
| 1 | CPU séquentiel + OpenMP | `src/cpu/attention_cpu.cpp` |
| 2 | CUDA baseline (3 kernels) | `src/cuda/v1_baseline/v1_baseline.cu` |
| 3 | mémoire : coalescence, shared memory, tiling, bank conflicts | `v2_coalesced/`, `v3_shared_tiled/`, `v3_shared_padded/` |
| 4 | softmax par réductions parallèles | `v4_softmax_reduction/` |
| 5 | fusion de kernels | `v5_fused/` |
| 6 | benchmarks et analyse | `bench.sh`, `plot.py`, `REPORT.md` |

## Prérequis
Linux, g++ ≥ 9 (C++17), CMake ≥ 3.18 (3.23 conseillé). Pour le GPU : CUDA Toolkit (`nvcc`) et un GPU NVIDIA.
Optionnel : OpenMP, Python 3 + `pip install -r requirements.txt` (pandas, matplotlib), Nsight (profilage).
Sans `nvcc`, **tout compile en mode CPU** : c'est le mode par défaut de `ATTN_ENABLE_CUDA=AUTO`.

## Compilation (sur le nœud de login)

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=<cc>     # ex. 86 pour cc 8.6 (sinon la compilation est plus lente)
cmake --build build -j                                  # à refaire après chaque modification
```

Options : `-DATTN_ENABLE_CUDA=AUTO|ON|OFF` (OFF = CPU seul), `-DATTN_ENABLE_OPENMP=OFF`, `-DATTN_BUILD_TESTS=OFF`,
`-DATTN_FAST_MATH=ON` (étude de précision), `-DATTN_CUDA_DEBUG_SYNC=ON` (synchronise après chaque lancement),
`-DATTN_V4_USE_V1_MATMUL=ON` (développement parallèle de l'étape 4, voir `docs/08_team_workflow.md`).
Raccourci : `scripts/build.sh [cpu|cuda|auto] [Release|Debug]`.

## Exécution sur un nœud GPU (Slurm, comme dans les TP)

```bash
srun --gres=shard:1 --cpus-per-task=4 --mem=4GB ./build/device_query          # identité du GPU, pics théoriques
srun --gres=shard:1 --cpus-per-task=4 --mem=4GB ./build/bench_attention --list
srun --gres=shard:1 --cpus-per-task=4 --mem=4GB ./build/bench_attention -k cuda_v1_baseline -n 1024 -d 64
sbatch scripts/run.sbatch ./build/bench_attention -k all -n 2048          # sortie : attention-<jobid>.out
./build/bench_attention --help                                             # tous les programmes ont --help
```
Machine locale avec GPU : même commandes, sans `srun`. Le GPU est partagé (`shard`) : **répétez** une mesure qui paraît étrange.

## Tests

```bash
cd build && ctest --output-on-failure           # ou : scripts/run_tests.sh build
./build/test_cpu_attention                       # détail de chaque cas
srun --gres=shard:1 --cpus-per-task=4 --mem=4GB ./build/test_cuda_attention
ATTN_ATOL=1e-4 ATTN_RTOL=1e-3 ctest              # tolérances FP32 configurables
srun --gres=shard:1 --cpus-per-task=4 --mem=4GB compute-sanitizer ./build/test_cuda_attention
```

| Résultat | Signification |
|---|---|
| `PASS` | fonctionnel et correct |
| `FAIL` | implémenté mais faux — **à corriger** |
| `Skipped` (code 77) | TODO pas encore implémenté, ou GPU/CUDA absent — **pas un succès** |

Tests déjà **fonctionnels** : `test_common` (dimensions, structures, tolérances, registre) et
`test_reference_oracle` (l'oracle double précision est vérifié à la main). **À activer par vous** : `test_cpu_attention`
(étape 1, se débloque dès que les 3 TODO CPU sont faits) et `test_cuda_attention` (étapes 2 à 5, une version à la fois).

## Benchmarks et graphiques (étape 6)

```bash
./build/bench_attention --predict -n 1024,4096 -d 64         # Predict : trafic mémoire et temps minimal
srun --gres=shard:1 --cpus-per-task=4 --mem=8GB scripts/bench.sh -o results/<team>.csv
python3 scripts/plot.py results/<team>.csv                   # -> results/<team>_figs/*.png
python3 scripts/summarize_results.py results/<team>.csv --n 1024      # tableau Markdown pour REPORT.md
scripts/profile_nsight.sh build cuda_v3_shared_tiled 1024 16 # compteurs matériels (Nsight)
```
Protocole (warm-up, répétitions, médiane, CUDA Events, vérification) : [`docs/05_benchmark_protocol.md`](docs/05_benchmark_protocol.md).

## Comment travailler une étape (boucle recommandée)
1. Lire la section correspondante de `docs/` et le `TODO` dans le code.
2. Écrire votre **prédiction** dans `REPORT.md` (encadrés *Predict*) **avant** de mesurer.
3. Implémenter le kernel ; supprimer `ATTN_KERNEL_TODO();` ; passer `kKernelsImplemented` à `true`.
4. `ctest` : la version passe de `Skipped` à `PASS` (ou `FAIL`, à corriger).
5. `bench_attention -k <version>` puis campagne `bench.sh` ; commenter les écarts à votre prédiction.

## Limites connues de cette livraison
- La partie CUDA (`src/cuda/`, `tests/test_cuda_attention.cu`, `device_query.cu`) n'a pas pu être compilée par `nvcc`
  (environnement de génération sans GPU) : seule une vérification syntaxique approchée a été faite. **Première action
  sur la machine GPU :** `cmake --build build` et corriger d'éventuelles fautes.
- Mémoire hôte paginable, stream par défaut, FP32, 1 séquence/1 tête (extensions : `docs/01_attention_math.md` §1.5).

## Licences
Code du projet : à définir par l'équipe. `include/args.hxx` : MIT, © Taylor C. Richberger et Pavel Belikov (voir son en-tête).
