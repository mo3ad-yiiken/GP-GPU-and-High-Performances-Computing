// -----------------------------------------------------------------------------
// * Name:       device_query.cu
// * Purpose:    Affiche les caractéristiques des GPU visibles (Q0.1 / Q0.2 du rapport)
// * Note:       STATUT : non compilé dans l'environnement de génération (pas de nvcc)
// -----------------------------------------------------------------------------
//
//   srun --gres=shard:1 --cpus-per-task=4 --mem=4GB ./build/device_query
//
// À relancer dès que vous changez de GPU : tous les « % du pic » en dépendent.

#include <cstdio>

#include "attention/cuda_attention.h"
#include "attention/cuda_check.h"

int main() {
  int runtime = 0, driver = 0, count = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  CUDA_CHECK(cudaGetDeviceCount(&count));

  std::printf("CUDA runtime %d.%d, driver %d.%d, %d device(s)\n", runtime / 1000,
              (runtime % 1000) / 10, driver / 1000, (driver % 1000) / 10, count);

  for (int dev = 0; dev < count; ++dev) {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    attn::CudaDeviceInfo info;
    if (attn::cuda_query_device(dev, &info) != attn::Status::Ok) return EXIT_FAILURE;

    std::printf("\n== Device %d: %s\n", dev, p.name);
    std::printf("  Compute capability          %d.%d\n", p.major, p.minor);
    std::printf("  Streaming multiprocessors   %d\n", p.multiProcessorCount);
    std::printf("  FP32 cores per SM           %d  (%d in total)\n", info.cores_per_sm,
                info.cores_per_sm * p.multiProcessorCount);
    std::printf("  Peak FP32 performance       %.0f GFLOP/s\n", info.peak_gflops);
    std::printf("  Global memory               %.1f GiB\n",
                p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Peak memory bandwidth       %.0f GB/s\n", info.bandwidth_gbs);
    std::printf("  L2 cache                    %d KiB\n", p.l2CacheSize / 1024);
    std::printf("\n  Warp size                   %d\n", p.warpSize);
    std::printf("  Max threads per block       %d\n", p.maxThreadsPerBlock);
    std::printf("  Max block dimensions        %d x %d x %d\n", p.maxThreadsDim[0],
                p.maxThreadsDim[1], p.maxThreadsDim[2]);
    std::printf("  Max grid dimensions         %d x %d x %d\n", p.maxGridSize[0],
                p.maxGridSize[1], p.maxGridSize[2]);
    std::printf("  Max threads per SM          %d\n", p.maxThreadsPerMultiProcessor);
    std::printf("  Registers per block         %d\n", p.regsPerBlock);
    std::printf("  Shared memory per block     %zu KiB (opt-in: %zu KiB)\n",
                p.sharedMemPerBlock / 1024, info.shared_mem_per_block_optin / 1024);
    std::printf("  Shared memory per SM        %zu KiB\n", p.sharedMemPerMultiprocessor / 1024);
    // Utile pour l'étape 5 : N maximal pour cuda_v5_fused_rows
    std::printf("\n  => cuda_v5_fused_rows : N max ~ %zu (shared memory par défaut), ~ %zu (opt-in)\n",
                p.sharedMemPerBlock / sizeof(float) - 256,
                info.shared_mem_per_block_optin / sizeof(float) - 256);
  }
  return EXIT_SUCCESS;
}
