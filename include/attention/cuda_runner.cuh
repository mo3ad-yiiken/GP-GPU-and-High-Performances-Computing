// =============================================================================
//  cuda_runner.cuh — orchestration hôte COMMUNE à toutes les versions GPU
//  (allocation, copies H2D, lancement, copie D2H, libération, chronométrage).
//
//  STATUT : IMPLÉMENTÉ mais NON COMPILÉ ici (pas de nvcc). Voir src/cuda/cuda_runner.cu.
//
//  Chaque version fournit seulement un LaunchFn : la fonction qui enchaîne SES kernels.
//  Temps mesurés :
//    alloc_ms  : cudaMalloc + synchronisation (horloge murale)
//    h2d_ms    : CUDA Events autour des 3 cudaMemcpy H→D
//    kernel_ms : CUDA Events autour du LaunchFn (tous les kernels)
//    d2h_ms    : CUDA Events autour du cudaMemcpy D→H
//    total_ms  : horloge murale de tout l'appel, libération comprise
// =============================================================================
#pragma once

#include "attention/common.h"
#include "attention/cuda_utils.cuh"

namespace attn {
namespace cuda {

struct DeviceWorkspace {
    DeviceBuffer Q, K, V, O;  // [N×D]
    DeviceBuffer S;           // [N×N] scores puis probabilités (vide si need_scores == false)
    DeviceBuffer Kt;          // [D×N] K transposée (vide si need_kt == false)
};

struct RunOptions {
    bool need_scores = true;  // allouer S (faux pour les versions fusionnées)
    bool need_kt = false;     // allouer Kt (version coalescée)
};

// Enchaîne les kernels d'une version. Doit renvoyer Status::Ok ou une erreur
// (vérifier cudaGetLastError() après chaque lancement).
using LaunchFn = Status (*)(const DeviceWorkspace&, const AttentionDims&, const LaunchConfig&,
                            cudaStream_t);

Status run_attention_on_device(const float* hQ, const float* hK, const float* hV, float* hO,
                               const AttentionDims& dims, const LaunchConfig& cfg,
                               const RunOptions& opt, LaunchFn launch, Timings* timings);

}  // namespace cuda
}  // namespace attn
