#
#include "attention/cpu_attention.h"

#include <math.h>  // expf

#include <algorithm>
#include <cstddef>
#include <new>
#include <vector>
#include "attention/timer.h"

namespace attn {

    bool cpu_openmp_available() {
        #ifdef _OPENMP
            return true;
        #else
            return false;
        #endif
    }

    // -----------------------------------------------------------------------------
    // Calcule les scores entre Q et K.
    // -----------------------------------------------------------------------------
    Status cpu_compute_scores(const float* Q, const float* K, float* S, const AttentionDims& dims, CpuExec exec) {

        const size_t N = dims.seq_len;
        const size_t D = dims.head_dim;
        const float scale = dims.scale();

        #pragma omp parallel for schedule(static) if(exec == CpuExec::OpenMP)
        for (size_t i = 0; i < N; i++) {
            for (size_t j = 0; j < N; j++) {
                float sum = 0.f;
                for (size_t k = 0; k < D; k++)
                    sum += Q[i * D + k] * K[j * D + k];
                S[i * N + j] = sum * scale;
            }
        }
        return Status::Ok;
    }

    // -----------------------------------------------------------------------------
    // -----------------------------------------------------------------------------
    Status cpu_softmax_rows(float* S, const AttentionDims& dims, CpuExec exec) {
        const std::ptrdiff_t n = dims.seq_len;

    #pragma omp parallel for schedule(static) if (exec == CpuExec::OpenMP)
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            float* row = S + i * n;

            float max_val = row[0];
            for (std::ptrdiff_t j = 1; j < n; ++j) max_val = std::max(max_val, row[j]);

            float sum = 0.0f;
            for (std::ptrdiff_t j = 0; j < n; ++j) {
                row[j] = expf(row[j] - max_val);
                sum += row[j];
            }

            for (std::ptrdiff_t j = 0; j < n; ++j) row[j] /= sum;
        }
        (void)exec; 
        return Status::Ok;
    }

    // -----------------------------------------------------------------------------

    // -----------------------------------------------------------------------------
    Status cpu_apply_values(const float* P, const float* V, float* O,
                            const AttentionDims& dims, CpuExec exec) {
        (void)P; (void)V; (void)O; (void)dims; (void)exec;
        return Status::NotImplemented;
    }

    // -----------------------------------------------------------------------------
    // 
    // -----------------------------------------------------------------------------
    static Status run_cpu_attention(CpuExec exec, const float* Q, const float* K, const float* V, float* O, const AttentionDims& dims, const LaunchConfig& cfg, Timings* timings) {
        Status st = validate_args(Q, K, V, O, dims, cfg);
        if (st != Status::Ok) return st;
        std::vector<float> S;
        try {
            S.resize(dims.scores_elems());
        } catch (const std::bad_alloc&) {
            return Status::OutOfMemory;
        }

        WallTimer timer;
        st = cpu_compute_scores(Q, K, S.data(), dims, exec);
        if (st != Status::Ok) return st;
        st = cpu_softmax_rows(S.data(), dims, exec);
        if (st != Status::Ok) return st;
        st = cpu_apply_values(S.data(), V, O, dims, exec);
        if (st != Status::Ok) return st;

        if (timings) {
            *timings = Timings{};
            timings->kernel_ms = timer.elapsed_ms();
            timings->total_ms = timings->kernel_ms;
        }
        return Status::Ok;
    }

    Status attention_cpu_seq(const float* Q, const float* K, const float* V, float* O, const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
        return run_cpu_attention(CpuExec::Sequential, Q, K, V, O, dims, cfg, t);
    }

    Status attention_cpu_omp(const float* Q, const float* K, const float* V, float* O, const AttentionDims& dims, const LaunchConfig& cfg, Timings* t) {
        return run_cpu_attention(CpuExec::OpenMP, Q, K, V, O, dims, cfg, t);
    }

} 
