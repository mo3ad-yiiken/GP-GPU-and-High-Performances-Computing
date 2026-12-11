// -----------------------------------------------------------------------------
// * Name:       cuda_check.h
// * Purpose:    Macros de vérification des appels CUDA, dans le style des TP (CGPU)
// * Note:       STATUT : non compilé dans l'environnement de génération (pas de nvcc)
// -----------------------------------------------------------------------------
//
//  Deux familles de macros coexistent dans ce projet :
//    CUDA_CHECK / CUDA_CHECK_KERNEL   (ce fichier)  : AFFICHENT l'erreur puis ARRÊTENT le programme.
//                                      Pour les programmes autonomes (device_query, tests ad hoc).
//    ATTN_CUDA_CHECK / ATTN_TRY       (cuda_utils.cuh) : RENVOIENT un attn::Status. Pour la
//                                      bibliothèque, afin que les tests puissent vérifier les erreurs
//                                      sans que le processus ne s'arrête.
#pragma once

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

/// Arrête le programme avec fichier/ligne si un appel au runtime CUDA échoue.
/// À mettre autour de *chaque* appel : sinon les erreurs CUDA sont silencieuses.
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n  %s\n",                   \
                   cudaGetErrorName(err_), __FILE__, __LINE__,                 \
                   cudaGetErrorString(err_));                                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

/// À placer après un lancement de kernel : détecte une configuration invalide
/// (trop de threads par bloc...) et, après synchronisation, les fautes dans le kernel.
#define CUDA_CHECK_KERNEL()                                                    \
  do {                                                                         \
    CUDA_CHECK(cudaGetLastError());                                            \
    CUDA_CHECK(cudaDeviceSynchronize());                                       \
  } while (0)
