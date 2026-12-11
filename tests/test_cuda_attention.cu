// =============================================================================
//  Tests CUDA (ÉTAPES 2 à 5). Compilés uniquement si CUDA est disponible.
//  STATUT : écrits mais NON COMPILÉS dans l'environnement de génération (pas de nvcc).
//
//  • Tests d'infrastructure (device, erreurs CUDA, buffers RAII) : fonctionnels dès qu'un GPU existe.
//  • Tests numériques par version : SKIP tant que la version est un squelette (NotImplemented),
//    puis PASS/FAIL automatiquement. Ils comparent le GPU à l'oracle double précision, pour
//    des N multiples ET non multiples de 8/16/32 et plusieurs (tile, threads).
// =============================================================================
#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "attention/common.h"
#include "attention/cuda_attention.h"
#include "attention/cuda_utils.cuh"
#include "attention/matrix.h"
#include "attention/reference.h"
#include "attention/registry.h"
#include "attention/verify.h"
#include "test_framework.h"

using namespace attn;

static AttentionDims dims(int n, int d) { AttentionDims x; x.seq_len = n; x.head_dim = d; return x; }

static void require_gpu() {
    CudaDeviceInfo info;
    Status s = cuda_query_device(0, &info);
    if (s == Status::NoDevice) SKIP_TEST("aucun GPU NVIDIA disponible");
    CHECK_MSG(s == Status::Ok, to_string(s));
}

TEST_CASE(cuda_device_query_reports_sane_values) {
    require_gpu();
    CudaDeviceInfo i;
    CHECK(cuda_query_device(0, &i) == Status::Ok);
    std::printf("         GPU: %s (sm_%d%d, %d SM, %zu MiB, smem/bloc %zu KiB, opt-in %zu KiB)\n",
                i.name.c_str(), i.sm_major, i.sm_minor, i.sm_count, i.global_mem_bytes >> 20,
                i.shared_mem_per_block >> 10, i.shared_mem_per_block_optin >> 10);
    CHECK(i.warp_size == 32);
    CHECK(i.max_threads_per_block >= 512);
    CHECK(i.shared_mem_per_block >= 16 * 1024);
    CHECK(cuda_query_device(9999, &i) == Status::InvalidArgument);
    CHECK(cuda_query_device(0, nullptr) == Status::InvalidArgument);
}

TEST_CASE(cuda_errors_are_converted_not_fatal) {
    cudaError_t e = cudaSetDevice(9999);   // indice invalide → erreur CUDA garantie
    Status s = cuda::from_error(e, "cudaSetDevice(9999)", __FILE__, __LINE__);
    cudaGetLastError();                     // nettoie l'erreur
    CHECK(s == Status::CudaError || s == Status::NoDevice);
    CHECK(cuda::from_error(cudaSuccess, "ok", __FILE__, __LINE__) == Status::Ok);
    CHECK(cuda::from_error(cudaErrorMemoryAllocation, "x", __FILE__, __LINE__) == Status::OutOfMemory);
}

TEST_CASE(device_buffer_roundtrip_and_oom_is_reported) {
    require_gpu();
    cuda::DeviceBuffer b;
    CHECK(b.allocate(1024) == Status::Ok);
    std::vector<float> h(1024), back(1024, 0.f);
    for (int i = 0; i < 1024; ++i) h[i] = float(i) * 0.5f;
    CHECK(cudaMemcpy(b.get(), h.data(), 4096, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(back.data(), b.get(), 4096, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(h == back);
    cuda::DeviceBuffer huge;   // ~ 2^60 octets : doit échouer proprement
    Status s = huge.allocate(size_t(1) << 58);
    cudaGetLastError();
    CHECK(s == Status::OutOfMemory || s == Status::CudaError);
}

static void check_cuda_impl(const char* name, bool sweep_tiles) {
    const ImplInfo* impl = find_implementation(name);
    CHECK(impl != nullptr);
    switch (probe_implementation(*impl)) {
        case ImplState::Skeleton: SKIP_TEST("TODO : kernels pas encore implémentés");
        case ImplState::NotCompiled: SKIP_TEST("CUDA non compilé");
        case ImplState::NoDevice: SKIP_TEST("aucun GPU");
        case ImplState::Error: CHECK_MSG(false, "probe a renvoyé une erreur inattendue");
        case ImplState::Ready: break;
    }
    const Tolerance tol = Tolerance::from_env();
    // multiples ET non multiples de 8/16/32 ; D non multiple également
    const std::pair<int, int> sizes[] = {{1, 1}, {7, 5}, {16, 16}, {31, 17}, {33, 64}, {100, 33}, {257, 64}, {512, 128}};
    const int tiles[] = {8, 16, 32};
    const int threads[] = {64, 256};
    for (auto nd : sizes)
        for (int t : (sweep_tiles ? std::vector<int>(tiles, tiles + 3) : std::vector<int>{16}))
            for (int th : threads) {
                const int n = nd.first, d = nd.second;
                Matrix Q(n, d), K(n, d), V(n, d), O(n, d, -999.f), R(n, d);
                Q.fill_random(1); K.fill_random(2); V.fill_random(3);
                reference_attention(Q.data(), K.data(), V.data(), R.data(), dims(n, d));
                LaunchConfig cfg; cfg.tile = t; cfg.threads = th;
                Timings tm;
                Status s = impl->fn(Q.data(), K.data(), V.data(), O.data(), dims(n, d), cfg, &tm);
                if (s == Status::Unsupported) continue;   // ex. v5_rows avec N trop grand
                CHECK_MSG(s == Status::Ok, std::string(name) + " status=" + to_string(s));
                CompareResult r = compare_arrays(O.data(), R.data(), O.size(), tol);
                CHECK_MSG(r.ok, std::string(name) + " N=" + std::to_string(n) + " D=" + std::to_string(d) +
                                    " tile=" + std::to_string(t) + " thr=" + std::to_string(th) + " " + r.summary());
                CHECK(tm.total_ms >= tm.kernel_ms);
                CHECK(tm.kernel_ms >= 0.0 && tm.h2d_ms >= 0.0 && tm.d2h_ms >= 0.0);
            }
}

TEST_CASE(cuda_v1_baseline_matches_reference) { check_cuda_impl("cuda_v1_baseline", false); }
TEST_CASE(cuda_v2_coalesced_matches_reference) { check_cuda_impl("cuda_v2_coalesced", false); }
TEST_CASE(cuda_v3_shared_tiled_matches_reference) { check_cuda_impl("cuda_v3_shared_tiled", true); }
TEST_CASE(cuda_v3_shared_padded_matches_reference) { check_cuda_impl("cuda_v3_shared_padded", true); }
TEST_CASE(cuda_v4_softmax_reduction_matches_reference) { check_cuda_impl("cuda_v4_softmax_reduction", true); }
TEST_CASE(cuda_v5_fused_rows_matches_reference) { check_cuda_impl("cuda_v5_fused_rows", false); }
TEST_CASE(cuda_v5_fused_online_matches_reference) { check_cuda_impl("cuda_v5_fused_online", true); }

TEST_CASE(cuda_versions_agree_with_each_other_on_extreme_scores) {
    // Scores très grands : vérifie la stabilité numérique de chaque softmax GPU (pas de NaN/Inf).
    const int n = 70, d = 32;
    Matrix Q(n, d), K(n, d), V(n, d), O(n, d), R(n, d);
    Q.fill_random(1, -8.f, 8.f); K.fill_random(2, -8.f, 8.f); V.fill_random(3);
    reference_attention(Q.data(), K.data(), V.data(), R.data(), dims(n, d));
    int checked = 0;
    for (const ImplInfo& i : all_implementations()) {
        if (i.backend != Backend::CUDA || probe_implementation(i) != ImplState::Ready) continue;
        Status s = i.fn(Q.data(), K.data(), V.data(), O.data(), dims(n, d), LaunchConfig{}, nullptr);
        CHECK_MSG(s == Status::Ok, i.name);
        CompareResult r = compare_arrays(O.data(), R.data(), O.size(), Tolerance::from_env());
        CHECK_MSG(r.ok, std::string(i.name) + " " + r.summary());
        ++checked;
    }
    if (checked == 0) SKIP_TEST("aucune version CUDA implémentée pour l'instant");
}

TEST_MAIN("test_cuda_attention (étapes 2-5)")
