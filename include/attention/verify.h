// verify.h — comparaison numérique FP32 avec tolérance configurable.
// STATUT : FONCTIONNEL
//
// Critère (identique à numpy.allclose) :  |got - ref| <= atol + rtol * |ref|
// Tolérances par défaut : atol = 1e-5, rtol = 1e-4.
// Surcharge possible par variables d'environnement : ATTN_ATOL, ATTN_RTOL.
#pragma once
#include <cstddef>
#include <string>

namespace attn {

struct Tolerance {
    double atol = 1e-5;
    double rtol = 1e-4;
    static Tolerance from_env();   // lit ATTN_ATOL / ATTN_RTOL si définies
};

struct CompareResult {
    bool ok = true;
    size_t n = 0;
    size_t num_bad = 0;
    size_t num_nonfinite = 0;   // NaN / Inf dans `got`
    size_t first_bad = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    std::string summary() const;
};

CompareResult compare_arrays(const float* got, const float* ref, size_t n, const Tolerance& tol);

}  // namespace attn
