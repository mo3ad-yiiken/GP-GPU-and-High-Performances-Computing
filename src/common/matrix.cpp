#include "attention/matrix.h"
#include <stdexcept>

namespace attn {

Matrix::Matrix(int rows, int cols, float init) : rows_(rows), cols_(cols) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("Matrix: dimensions négatives");
    data_.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), init);
}

void Matrix::fill(float v) { data_.assign(data_.size(), v); }

void Matrix::fill_random(uint32_t seed, float lo, float hi) {
    XorShift32 rng(seed);
    for (float& x : data_) x = rng.uniform(lo, hi);
}

}  // namespace attn
