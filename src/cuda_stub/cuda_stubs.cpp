// Compilé UNIQUEMENT quand le projet est configuré sans CUDA (ATTN_ENABLE_CUDA=OFF
// ou nvcc introuvable en mode AUTO). Permet au reste du projet (registre, tests,
// benchmarks) de se lier sans modification.
#include "attention/cuda_attention.h"

namespace attn {

bool cuda_is_compiled() { return false; }

Status cuda_query_device(int, CudaDeviceInfo*) { return Status::NotCompiled; }

#define ATTN_CUDA_STUB(fn)                                                                    \
    Status fn(const float*, const float*, const float*, float*, const AttentionDims&,         \
              const LaunchConfig&, Timings*) {                                                \
        return Status::NotCompiled;                                                           \
    }

ATTN_CUDA_STUB(attention_cuda_v1_baseline)
ATTN_CUDA_STUB(attention_cuda_v2_coalesced)
ATTN_CUDA_STUB(attention_cuda_v3_shared_tiled)
ATTN_CUDA_STUB(attention_cuda_v3_shared_padded)
ATTN_CUDA_STUB(attention_cuda_v4_softmax_reduction)
ATTN_CUDA_STUB(attention_cuda_v5_fused_rows)
ATTN_CUDA_STUB(attention_cuda_v5_fused_online)

}  // namespace attn
