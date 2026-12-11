#include "attention/reference.h"
#include <cmath>
#include <limits>
#include <vector>

namespace attn {

void reference_attention(const float* Q, const float* K, const float* V, float* O,
                         const AttentionDims& dims) {
    const size_t N = static_cast<size_t>(dims.seq_len);
    const size_t D = static_cast<size_t>(dims.head_dim);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> s(N);
    for (size_t i = 0; i < N; ++i) {
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < N; ++j) {
            double acc = 0.0;
            for (size_t k = 0; k < D; ++k) acc += static_cast<double>(Q[i * D + k]) * K[j * D + k];
            s[j] = acc * scale;
            if (s[j] > mx) mx = s[j];
        }
        double sum = 0.0;
        for (size_t j = 0; j < N; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        for (size_t c = 0; c < D; ++c) {
            double acc = 0.0;
            for (size_t j = 0; j < N; ++j) acc += s[j] * V[j * D + c];
            O[i * D + c] = static_cast<float>(acc / sum);
        }
    }
}

}  // namespace attn
