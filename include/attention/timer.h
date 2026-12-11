// timer.h — chronomètre mural (std::chrono). STATUT : FONCTIONNEL
// Pour mesurer le GPU, utiliser les CUDA Events (voir cuda_utils.cuh / cuda_runner.cu).
#pragma once
#include <chrono>

namespace attn {
class WallTimer {
public:
    WallTimer() { start(); }
    void start() { t0_ = Clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
    }
private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0_;
};
}  // namespace attn
