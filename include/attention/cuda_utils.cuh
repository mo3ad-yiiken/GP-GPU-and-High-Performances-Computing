// =============================================================================
//  cuda_utils.cuh — utilitaires CUDA : gestion d'erreurs, buffers RAII, événements.
//
//  STATUT : IMPLÉMENTÉ mais NON COMPILÉ dans l'environnement de génération (pas de nvcc).
//           À compiler en premier sur une machine NVIDIA ; corriger les éventuelles fautes ici.
// =============================================================================
#pragma once

#include <cuda_runtime.h>

#include <cstdio>

#include "attention/common.h"
#include "attention/cuda_check.h"   // CUDA_CHECK / CUDA_CHECK_KERNEL (style TP)

namespace attn {
namespace cuda {

// Convertit un cudaError_t en Status (et journalise sur stderr).
inline Status from_error(cudaError_t e, const char* expr, const char* file, int line) {
    if (e == cudaSuccess) return Status::Ok;
    std::fprintf(stderr, "[CUDA] %s:%d: %s -> %s\n", file, line, expr, cudaGetErrorString(e));
    if (e == cudaErrorMemoryAllocation) return Status::OutOfMemory;
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) return Status::NoDevice;
    return Status::CudaError;
}

// Buffer FP32 sur le GPU, non copiable, libéré automatiquement.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) { release(); ptr_ = o.ptr_; n_ = o.n_; o.ptr_ = nullptr; o.n_ = 0; }
        return *this;
    }
    ~DeviceBuffer() { release(); }

    // Alloue n floats (n == 0 : buffer vide, get() == nullptr).
    Status allocate(size_t n);
    float* get() const { return ptr_; }
    size_t size() const { return n_; }

private:
    void release() { if (ptr_) cudaFree(ptr_); ptr_ = nullptr; n_ = 0; }
    float* ptr_ = nullptr;
    size_t n_ = 0;
};

// Événement CUDA RAII (mesure fiable du temps GPU).
class CudaEvent {
public:
    CudaEvent() = default;
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() { if (e_) cudaEventDestroy(e_); }
    cudaError_t create() { return cudaEventCreate(&e_); }
    cudaError_t record(cudaStream_t s = 0) { return cudaEventRecord(e_, s); }
    cudaEvent_t get() const { return e_; }
    // Temps écoulé entre deux événements enregistrés (l'événement `b` doit être terminé).
    static float elapsed_ms(const CudaEvent& a, const CudaEvent& b) {
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a.e_, b.e_);
        return ms;
    }
private:
    cudaEvent_t e_ = nullptr;
};

inline Status DeviceBuffer::allocate(size_t n) {
    release();
    if (n == 0) return Status::Ok;
    float* p = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float));
    if (e != cudaSuccess) return from_error(e, "cudaMalloc", __FILE__, __LINE__);
    ptr_ = p;
    n_ = n;
    return Status::Ok;
}

}  // namespace cuda
}  // namespace attn

// À utiliser dans une fonction qui RETOURNE Status.
#define ATTN_CUDA_CHECK(call)                                                           \
    do {                                                                                \
        cudaError_t e_ = (call);                                                        \
        if (e_ != cudaSuccess)                                                          \
            return ::attn::cuda::from_error(e_, #call, __FILE__, __LINE__);             \
    } while (0)

// Propage un Status non-Ok.
#define ATTN_TRY(expr)                                                                  \
    do {                                                                                \
        ::attn::Status s_ = (expr);                                                     \
        if (s_ != ::attn::Status::Ok) return s_;                                        \
    } while (0)

// Placé dans le corps de chaque kernel SQUELETTE : arrête le GPU (erreur CUDA visible)
// plutôt que de produire silencieusement des résultats faux. SUPPRIMER en implémentant.
#define ATTN_KERNEL_TODO() __trap()
