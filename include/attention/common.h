// =============================================================================
//  common.h — types communs à toutes les implémentations (CPU et CUDA)
//
//  STATUT : FONCTIONNEL (implémenté et testé, voir tests/test_common.cpp)
//
//  Ces types forment l'INTERFACE STABLE entre les trois parties du projet.
//  Ne pas les modifier sans prévenir l'équipe (voir docs/08_team_workflow.md).
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace attn {

// Code de retour de TOUTES les fonctions d'attention (pas d'exceptions côté GPU).
enum class Status {
    Ok = 0,
    NotImplemented,   // squelette : le TODO n'est pas encore réalisé
    InvalidArgument,  // pointeur nul, dimension <= 0, tile invalide, ...
    Unsupported,      // combinaison valide mais non supportée (ex. N trop grand pour la shared memory)
    OutOfMemory,
    CudaError,        // une API CUDA a échoué (message écrit sur stderr)
    NoDevice,         // aucun GPU NVIDIA utilisable
    NotCompiled       // le projet a été compilé sans CUDA (ATTN_ENABLE_CUDA=OFF)
};
const char* to_string(Status s);

// Dimensions d'un problème d'attention.
// Étape actuelle : 1 séquence, 1 tête (heads == batch == 1), FP32, row-major.
//   Q, K, V, O : matrices [seq_len x head_dim]
//   S / P      : matrice  [seq_len x seq_len]  (scores puis probabilités)
struct AttentionDims {
    int seq_len = 0;   // N
    int head_dim = 0;  // D
    int heads = 1;     // réservé : extension multi-head (doit valoir 1)
    int batch = 1;     // réservé : extension batching   (doit valoir 1)

    size_t qkv_elems() const { return static_cast<size_t>(seq_len) * head_dim; }
    size_t scores_elems() const { return static_cast<size_t>(seq_len) * seq_len; }
    float scale() const { return 1.0f / std::sqrt(static_cast<float>(head_dim)); }

    // Convention FLOPs (documentée dans docs/05_benchmark_protocol.md) :
    //   Q·Kᵀ : 2·N²·D     P·V : 2·N²·D     softmax : ~5 opérations par élément de S
    double flops_matmul() const { return 4.0 * seq_len * static_cast<double>(seq_len) * head_dim; }
    double flops_softmax() const { return 5.0 * seq_len * static_cast<double>(seq_len); }
    double flops() const { return flops_matmul() + flops_softmax(); }

    bool is_valid(std::string* why = nullptr) const;
};

// Paramètres de lancement GPU (ignorés par les versions CPU).
struct LaunchConfig {
    int tile = 16;      // côté de tuile / de bloc 2D : 8, 16 ou 32
    int threads = 256;  // threads par bloc pour les kernels 1D (softmax, réductions) : puissance de 2 dans [32, 1024]
    bool is_valid(std::string* why = nullptr) const;
};

// Décomposition des temps (en millisecondes). Chaque implémentation remplit ce qu'elle peut :
//   CPU : kernel_ms = total_ms = temps de calcul
//   GPU : mesures par CUDA Events (alloc_ms mesuré par horloge murale, cudaMalloc étant synchrone)
struct Timings {
    double total_ms = 0.0;   // alloc + H2D + kernels + D2H + free
    double alloc_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;  // somme de tous les kernels (événements autour des lancements)
    double d2h_ms = 0.0;
};

// Signature UNIQUE de toute implémentation. Pointeurs HÔTE (le wrapper GPU gère
// allocation + transferts), ce qui permet de comparer CPU et GPU par la même interface.
using AttentionFn = Status (*)(const float* Q, const float* K, const float* V, float* O,
                               const AttentionDims& dims, const LaunchConfig& cfg,
                               Timings* timings /* peut être nullptr */);

// Vérifications communes (pointeurs non nuls, dims et cfg valides).
Status validate_args(const float* Q, const float* K, const float* V, const float* O,
                     const AttentionDims& dims, const LaunchConfig& cfg);

}  // namespace attn
