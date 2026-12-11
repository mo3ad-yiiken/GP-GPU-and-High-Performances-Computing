// matrix.h — matrice FP32 row-major (propriétaire de sa mémoire hôte) + RNG déterministe.
// STATUT : FONCTIONNEL
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace attn {

// Générateur xorshift32 : même séquence sur toutes les plateformes (contrairement
// aux std::*_distribution), indispensable pour des benchmarks et tests reproductibles.
struct XorShift32 {
    uint32_t state;
    explicit XorShift32(uint32_t seed) : state(seed ? seed : 0x9E3779B9u) {}
    uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return state = x;
    }
    // uniforme dans [lo, hi)
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f));
    }
};

class Matrix {
public:
    Matrix() = default;
    Matrix(int rows, int cols, float init = 0.0f);

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    size_t size() const { return data_.size(); }
    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    float& operator()(int r, int c) { return data_[static_cast<size_t>(r) * cols_ + c]; }
    float operator()(int r, int c) const { return data_[static_cast<size_t>(r) * cols_ + c]; }

    void fill(float v);
    void fill_random(uint32_t seed, float lo = -1.0f, float hi = 1.0f);

private:
    int rows_ = 0;
    int cols_ = 0;
    std::vector<float> data_;
};

}  // namespace attn
