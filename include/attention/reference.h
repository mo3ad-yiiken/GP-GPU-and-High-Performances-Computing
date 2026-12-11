// reference.h — ORACLE de test (pas un livrable des étudiants).
// STATUT : FONCTIONNEL
//
// Attention naïve calculée en double précision avec softmax stable. Sert UNIQUEMENT à
// valider (a) l'infrastructure de test et (b) les implémentations CPU/GPU que l'équipe écrit.
// Elle est volontairement distincte de l'étape 1 (cpu_attention.h) qui reste à implémenter.
#pragma once
#include "attention/common.h"

namespace attn {
void reference_attention(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims);
}
