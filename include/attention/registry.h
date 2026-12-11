// registry.h — catalogue de toutes les implémentations (utilisé par tests et benchmarks).
// STATUT : FONCTIONNEL
//
// Pour ajouter une implémentation : l'ajouter dans src/common/registry.cpp.
// Tests et benchmarks la découvrent automatiquement.
#pragma once
#include <string>
#include <vector>
#include "attention/common.h"

namespace attn {

enum class Backend { CPU, CUDA };

struct ImplInfo {
    const char* name;         // identifiant CSV / CLI, ex. "cuda_v3_shared_tiled"
    const char* description;
    Backend backend;
    int step;                 // étape du projet (1..5)
    AttentionFn fn;
    bool uses_tile;           // LaunchConfig::tile a un effet
    bool uses_threads;        // LaunchConfig::threads a un effet
};

const std::vector<ImplInfo>& all_implementations();
const ImplInfo* find_implementation(const std::string& name);

// État RÉEL d'une implémentation, déterminé en l'appelant sur un mini-problème.
enum class ImplState {
    Ready,        // fonctionne
    Skeleton,     // renvoie NotImplemented (TODO à réaliser)
    NotCompiled,  // backend CUDA absent du binaire
    NoDevice,     // CUDA compilé mais aucun GPU
    Error         // échec inattendu
};
ImplState probe_implementation(const ImplInfo& impl);
const char* to_string(ImplState s);

}  // namespace attn
