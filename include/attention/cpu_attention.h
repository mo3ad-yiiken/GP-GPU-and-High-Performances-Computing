// =============================================================================
//  cpu_attention.h — ÉTAPE 1 : baseline CPU (séquentielle + OpenMP)
//
//  STATUT : SQUELETTE. Les trois fonctions cpu_* renvoient Status::NotImplemented
//           tant que leur TODO n'est pas réalisé. attention_cpu_seq/omp sont des
//           orchestrateurs fonctionnels qui propagent ce statut.
// =============================================================================
#pragma once
#include "attention/common.h"

namespace attn {

enum class CpuExec { Sequential, OpenMP };

// true si le binaire a été compilé avec OpenMP (macro _OPENMP).
bool cpu_openmp_available();

// S = (Q × Kᵀ) / sqrt(D).   Q,K : [N×D]   S : [N×N]   (tous row-major)
Status cpu_compute_scores(const float* Q, const float* K, float* S,
                          const AttentionDims& dims, CpuExec exec);

// Softmax ligne par ligne, EN PLACE : S devient P (chaque ligne somme à 1).
Status cpu_softmax_rows(float* S, const AttentionDims& dims, CpuExec exec);

// O = P × V.   P : [N×N]   V : [N×D]   O : [N×D]
Status cpu_apply_values(const float* P, const float* V, float* O,
                        const AttentionDims& dims, CpuExec exec);

// Pipelines complets (signature AttentionFn, pointeurs hôte).
Status attention_cpu_seq(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims, const LaunchConfig& cfg, Timings* t);
Status attention_cpu_omp(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims, const LaunchConfig& cfg, Timings* t);

}  // namespace attn
