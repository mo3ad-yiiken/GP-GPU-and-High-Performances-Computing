// =============================================================================
//  attention_cpu.cpp — ÉTAPE 1 : baseline CPU
//
//  STATUT : cpu_softmax_rows est implémentée ; restent deux fonctions à implémenter
//           (cpu_compute_scores, cpu_apply_values). Tant qu'elles renvoient
//           Status::NotImplemented, les tests tests/test_cpu_attention.cpp sont SKIPPED.
//
//  Propriétaire suggéré : Étudiant A (voir docs/08_team_workflow.md)
// =============================================================================
#include "attention/cpu_attention.h"

#include <math.h>  // expf

#include <algorithm>
#include <cstddef>
#include <new>
#include <vector>

#include "attention/timer.h"

namespace attn {

bool cpu_openmp_available() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 1.1) — Scores d'attention  S = (Q × Kᵀ) / sqrt(D)
//   Entrées : Q, K  [N×D] row-major ; dims.seq_len = N, dims.head_dim = D ; exec
//   Sortie  : S     [N×N] row-major, déjà allouée par l'appelant
//             S[i*N + j] = ( Σ_{k<D} Q[i*D+k] * K[j*D+k] ) * dims.scale()
//   Points techniques :
//     * NE PAS construire Kᵀ explicitement : K[j*D+k] est déjà lu en continu sur k.
//     * Accumuler dans un float local (ou double si on veut une version « précise »).
//     * Indices en size_t : N*N dépasse INT_MAX pour N > 46340.
//     * OpenMP : « #pragma omp parallel for schedule(static) if(exec == CpuExec::OpenMP) »
//       sur la boucle externe i (les lignes sont indépendantes → pas de réduction).
//   Retour : Status::Ok quand implémenté (supprimer le return NotImplemented).
// -----------------------------------------------------------------------------
Status cpu_compute_scores(const float* Q, const float* K, float* S,
                          const AttentionDims& dims, CpuExec exec) {
    (void)Q; (void)K; (void)S; (void)dims; (void)exec;
    return Status::NotImplemented;
}

// -----------------------------------------------------------------------------
// Softmax ligne par ligne, EN PLACE (étape 1.2)
//   Entrée/Sortie : S [N×N] ; après appel S[i][:] est une distribution (somme = 1).
//   On soustrait le max de la ligne avant expf() : le plus grand exposant vaut alors 0,
//   donc pas de débordement (expf(x) = Inf en FP32 dès que x > ~88), et la somme est >= 1.
//   Les lignes sont indépendantes : OpenMP sur i, sans réduction entre threads.
// -----------------------------------------------------------------------------
Status cpu_softmax_rows(float* S, const AttentionDims& dims, CpuExec exec) {
    const std::ptrdiff_t n = dims.seq_len;

#pragma omp parallel for schedule(static) if (exec == CpuExec::OpenMP)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        float* row = S + i * n;

        float max_val = row[0];
        for (std::ptrdiff_t j = 1; j < n; ++j) max_val = std::max(max_val, row[j]);

        float sum = 0.0f;
        for (std::ptrdiff_t j = 0; j < n; ++j) {
            row[j] = expf(row[j] - max_val);
            sum += row[j];
        }

        for (std::ptrdiff_t j = 0; j < n; ++j) row[j] /= sum;
    }
    (void)exec; 
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// TODO(ÉTAPE 1.3) — Sortie  O = P × V
//   Entrées : P [N×N] (lignes normalisées), V [N×D]
//   Sortie  : O [N×D] ;  O[i*D + c] = Σ_{j<N} P[i*N + j] * V[j*D + c]
//   Points techniques :
//     * Ordre de boucles i → j → c : lit V[j][:] en continu (cache-friendly), à comparer
//       avec i → c → j (accès à V avec un pas de D : mauvais pour le cache). À documenter
//       dans le rapport (c'est l'analogue CPU de la coalescence GPU).
//     * Initialiser O[i][:] à 0 avant d'accumuler.
//     * OpenMP : parallel for sur i (chaque thread écrit sa propre ligne de O).
// -----------------------------------------------------------------------------
Status cpu_apply_values(const float* P, const float* V, float* O,
                        const AttentionDims& dims, CpuExec exec) {
            const std::ptrdiff_t n = dims.seq_len;
            const std::ptrdiff_t d = dims.head_dim;

            std::fill(O, O + n * d,0.0f);

            #pragma omp parallel for schedule(static) if (exec == CpuExec::OpenMP)
            for (std::ptrdiff_t i = 0; i < n; ++i) {
                for (std::ptrdiff_t j = 0; j < n; ++j) {
                    const float p = P[i * n + j];

                    for (std::ptrdiff_t c = 0; c < d; ++c) {
                        O[i * d + c] += p * V[j * d + c];
                    }
                }
            }

            (void)exec;
            return Status::Ok;
}

// -----------------------------------------------------------------------------
// Orchestrateur (FONCTIONNEL) : alloue S, enchaîne les 3 étapes et chronomètre.
// -----------------------------------------------------------------------------
static Status run_cpu_attention(CpuExec exec, const float* Q, const float* K, const float* V,
                                float* O, const AttentionDims& dims, const LaunchConfig& cfg,
                                Timings* timings) {
    Status st = validate_args(Q, K, V, O, dims, cfg);
    if (st != Status::Ok) return st;

    std::vector<float> S;
    try {
        S.resize(dims.scores_elems());
    } catch (const std::bad_alloc&) {
        return Status::OutOfMemory;
    }

    WallTimer timer;
    st = cpu_compute_scores(Q, K, S.data(), dims, exec);
    if (st != Status::Ok) return st;
    st = cpu_softmax_rows(S.data(), dims, exec);
    if (st != Status::Ok) return st;
    st = cpu_apply_values(S.data(), V, O, dims, exec);
    if (st != Status::Ok) return st;

    if (timings) {
        *timings = Timings{};
        timings->kernel_ms = timer.elapsed_ms();
        timings->total_ms = timings->kernel_ms;
    }
    return Status::Ok;
}

Status attention_cpu_seq(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    return run_cpu_attention(CpuExec::Sequential, Q, K, V, O, dims, cfg, t);
}

Status attention_cpu_omp(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
    return run_cpu_attention(CpuExec::OpenMP, Q, K, V, O, dims, cfg, t);
}

}  // namespace attn
