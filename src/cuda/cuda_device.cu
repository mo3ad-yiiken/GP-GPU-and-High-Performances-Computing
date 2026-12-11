// STATUT : implémenté, NON COMPILÉ dans l'environnement de génération.
#include "attention/cuda_attention.h"
#include "attention/cuda_utils.cuh"

namespace attn {

// Cœurs FP32 par SM selon la compute capability (CUDA C++ Programming Guide, « Compute
// Capabilities »). Même table que device_info.h du TP 1.
static int fp32_cores_per_sm(int major, int minor) {
    switch (major) {
        case 3: return 192;
        case 5: return 128;
        case 6: return minor == 0 ? 64 : 128;
        case 7: return 64;
        case 8: return minor == 0 ? 64 : 128;
        default: return 128;  // Hopper, Blackwell...
    }
}

bool cuda_is_compiled() { return true; }

Status cuda_query_device(int device, CudaDeviceInfo* info) {
    if (!info) return Status::InvalidArgument;
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        cudaGetLastError();
        return Status::NoDevice;
    }
    if (device < 0 || device >= count) return Status::InvalidArgument;

    cudaDeviceProp p;
    ATTN_CUDA_CHECK(cudaGetDeviceProperties(&p, device));
    int optin = 0;
    ATTN_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));

    int clock_khz = 0, mem_clock_khz = 0, bus_width_bits = 0;
    ATTN_CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
    ATTN_CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
    ATTN_CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device));

    info->name = p.name;
    info->sm_major = p.major;
    info->sm_minor = p.minor;
    info->sm_count = p.multiProcessorCount;
    info->max_threads_per_block = p.maxThreadsPerBlock;
    info->warp_size = p.warpSize;
    info->global_mem_bytes = p.totalGlobalMem;
    info->shared_mem_per_block = p.sharedMemPerBlock;
    info->shared_mem_per_block_optin = static_cast<size_t>(optin);
    info->cores_per_sm = fp32_cores_per_sm(p.major, p.minor);
    // pic = #SM x cœurs/SM x 2 flops (FMA) x fréquence
    info->peak_gflops = 2.0 * p.multiProcessorCount * info->cores_per_sm * clock_khz * 1e-6;
    // bande passante = 2 (double data rate) x fréquence mémoire x largeur du bus en octets
    info->bandwidth_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width_bits / 8) * 1e-9;
    return Status::Ok;
}

}  // namespace attn
