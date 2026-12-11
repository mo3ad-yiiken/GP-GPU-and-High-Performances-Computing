// STATUT : implémenté, NON COMPILÉ dans l'environnement de génération.
#include "attention/cuda_runner.cuh"
#include "attention/timer.h"

namespace attn {
namespace cuda {

Status run_attention_on_device(const float* hQ, const float* hK, const float* hV, float* hO,
                               const AttentionDims& dims, const LaunchConfig& cfg,
                               const RunOptions& opt, LaunchFn launch, Timings* timings) {
    ATTN_TRY(validate_args(hQ, hK, hV, hO, dims, cfg));
    if (!launch) return Status::InvalidArgument;

    int device_count = 0;
    cudaError_t e = cudaGetDeviceCount(&device_count);
    if (e != cudaSuccess || device_count == 0) {
        cudaGetLastError();  // efface l'erreur « sticky »
        return Status::NoDevice;
    }

    Timings local;
    Timings* t = timings ? timings : &local;
    *t = Timings{};

    WallTimer wall;
    {  // portée de l'espace de travail : cudaFree appelé avant la mesure de total_ms
        DeviceWorkspace ws;
        const size_t n_qkv = dims.qkv_elems();
        const size_t bytes = n_qkv * sizeof(float);

        // 1) Allocation
        WallTimer alloc_timer;
        ATTN_TRY(ws.Q.allocate(n_qkv));
        ATTN_TRY(ws.K.allocate(n_qkv));
        ATTN_TRY(ws.V.allocate(n_qkv));
        ATTN_TRY(ws.O.allocate(n_qkv));
        if (opt.need_scores) ATTN_TRY(ws.S.allocate(dims.scores_elems()));
        if (opt.need_kt) ATTN_TRY(ws.Kt.allocate(n_qkv));
        ATTN_CUDA_CHECK(cudaDeviceSynchronize());
        t->alloc_ms = alloc_timer.elapsed_ms();

        // 2) Événements
        CudaEvent ev_start, ev_h2d, ev_kernel, ev_end;
        ATTN_CUDA_CHECK(ev_start.create());
        ATTN_CUDA_CHECK(ev_h2d.create());
        ATTN_CUDA_CHECK(ev_kernel.create());
        ATTN_CUDA_CHECK(ev_end.create());

        // 3) Host → Device
        ATTN_CUDA_CHECK(ev_start.record());
        ATTN_CUDA_CHECK(cudaMemcpy(ws.Q.get(), hQ, bytes, cudaMemcpyHostToDevice));
        ATTN_CUDA_CHECK(cudaMemcpy(ws.K.get(), hK, bytes, cudaMemcpyHostToDevice));
        ATTN_CUDA_CHECK(cudaMemcpy(ws.V.get(), hV, bytes, cudaMemcpyHostToDevice));
        ATTN_CUDA_CHECK(ev_h2d.record());

        // 4) Kernels (stream par défaut)
        ATTN_TRY(launch(ws, dims, cfg, /*stream=*/0));
        ATTN_CUDA_CHECK(cudaGetLastError());
#ifdef ATTN_CUDA_DEBUG_SYNC
        ATTN_CUDA_CHECK(cudaDeviceSynchronize());  // localise les erreurs d'exécution des kernels
#endif
        ATTN_CUDA_CHECK(ev_kernel.record());

        // 5) Device → Host (renvoie aussi les erreurs asynchrones des kernels)
        ATTN_CUDA_CHECK(cudaMemcpy(hO, ws.O.get(), bytes, cudaMemcpyDeviceToHost));
        ATTN_CUDA_CHECK(ev_end.record());
        ATTN_CUDA_CHECK(cudaEventSynchronize(ev_end.get()));

        t->h2d_ms = CudaEvent::elapsed_ms(ev_start, ev_h2d);
        t->kernel_ms = CudaEvent::elapsed_ms(ev_h2d, ev_kernel);
        t->d2h_ms = CudaEvent::elapsed_ms(ev_kernel, ev_end);
    }
    t->total_ms = wall.elapsed_ms();
    return Status::Ok;
}

}  // namespace cuda
}  // namespace attn
