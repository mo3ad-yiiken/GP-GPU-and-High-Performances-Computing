// =============================================================================
//  Tests de l'ÉTAPE 1 (CPU). STATUT : tests écrits et exécutables ; ils sont SKIP tant que
//  les TODO de src/cpu/attention_cpu.cpp ne sont pas réalisés (NotImplemented).
//  Dès qu'une fonction est implémentée, son test devient PASS ou FAIL automatiquement.
// =============================================================================
#include <cmath>
#include <vector>

#include "attention/common.h"
#include "attention/cpu_attention.h"
#include "attention/matrix.h"
#include "attention/reference.h"
#include "attention/verify.h"
#include "test_framework.h"

using namespace attn;

static AttentionDims dims(int n, int d) { AttentionDims x; x.seq_len = n; x.head_dim = d; return x; }

// Tailles : multiples et NON multiples de 8/16/32, cas dégénérés compris.
static const std::pair<int, int> kSizes[] = {{1, 1}, {1, 8}, {5, 3}, {17, 9}, {32, 32},
                                             {33, 31}, {63, 64}, {100, 17}, {129, 64}};

TEST_CASE(cpu_scores_match_manual_computation) {
    const int n = 6, d = 5;
    Matrix Q(n, d), K(n, d);
    Q.fill_random(11); K.fill_random(12);
    std::vector<float> S(n * n, -999.f);
    REQUIRE_OK_OR_SKIP(cpu_compute_scores(Q.data(), K.data(), S.data(), dims(n, d), CpuExec::Sequential));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0;
            for (int k = 0; k < d; ++k) acc += double(Q(i, k)) * K(j, k);
            CHECK_NEAR(S[i * n + j], acc / std::sqrt(double(d)), 1e-5);
        }
}

TEST_CASE(cpu_softmax_rows_sum_to_one_and_are_stable) {
    const int n = 9;
    std::vector<float> S(n * n);
    XorShift32 rng(5);
    for (float& x : S) x = rng.uniform(-100.f, 100.f);   // scores extrêmes : exp() naïf déborderait
    std::vector<float> copy = S;
    REQUIRE_OK_OR_SKIP(cpu_softmax_rows(S.data(), dims(n, 4), CpuExec::Sequential));
    for (int i = 0; i < n; ++i) {
        double sum = 0, mx = -1e300;
        for (int j = 0; j < n; ++j) mx = std::max<double>(mx, copy[i * n + j]);
        double ref_sum = 0;
        for (int j = 0; j < n; ++j) ref_sum += std::exp(copy[i * n + j] - mx);
        for (int j = 0; j < n; ++j) {
            CHECK(std::isfinite(S[i * n + j]));
            CHECK_NEAR(S[i * n + j], std::exp(copy[i * n + j] - mx) / ref_sum, 1e-5);
            sum += S[i * n + j];
        }
        CHECK_NEAR(sum, 1.0, 1e-5);
    }
}

TEST_CASE(cpu_softmax_uniform_row) {
    // Ligne constante → toutes les probabilités valent 1/N, quelle que soit la constante.
    // 100 et -200 feraient respectivement déborder et s'annuler un expf() sans soustraction du max.
    const float constants[] = {0.f, 3.5f, 100.f, -200.f};
    for (CpuExec exec : {CpuExec::Sequential, CpuExec::OpenMP})
        for (int n : {1, 7, 32, 33}) {
            std::vector<float> S(size_t(n) * n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) S[i * n + j] = constants[i % 4];
            REQUIRE_OK_OR_SKIP(cpu_softmax_rows(S.data(), dims(n, 4), exec));
            for (float p : S) CHECK_NEAR(p, 1.0 / n, 1e-6);
        }
}

TEST_CASE(cpu_apply_values_matches_manual_product) {
    const int n = 7, d = 4;
    Matrix P(n, n), V(n, d);
    P.fill_random(21, 0.f, 1.f);
    V.fill_random(22);

    for (CpuExec exec : {CpuExec::Sequential, CpuExec::OpenMP}) {
        std::vector<float> O(n * d, -999.f);

        REQUIRE_OK_OR_SKIP(cpu_apply_values(
            P.data(), V.data(), O.data(), dims(n, d), exec));

        for (int i = 0; i < n; ++i)
            for (int c = 0; c < d; ++c) {
                double acc = 0;
                for (int j = 0; j < n; ++j)
                    acc += double(P(i, j)) * V(j, c);

                CHECK_NEAR(O[i * d + c], acc, 1e-5);
            }
    }
}


TEST_CASE(cpu_single_token_returns_V) {
    const int n = 1, d = 8;

    Matrix Q(n, d), K(n, d), V(n, d), O(n, d, -999.f);

    Q.fill_random(31);
    K.fill_random(32);
    V.fill_random(33);

    for (AttentionFn fn : {attention_cpu_seq, attention_cpu_omp}) {
        REQUIRE_OK_OR_SKIP(fn(Q.data(), K.data(), V.data(),
                              O.data(), dims(n, d),
                              LaunchConfig{}, nullptr));

        for (int c = 0; c < d; ++c) {
            CHECK_NEAR(O(0, c), V(0, c), 1e-6);
        }
    }
}

static void check_full_pipeline(AttentionFn fn, const char* label) {
    Tolerance tol = Tolerance::from_env();
    for (auto nd : kSizes) {
        const int n = nd.first, d = nd.second;
        Matrix Q(n, d), K(n, d), V(n, d), O(n, d, -999.f), R(n, d);
        Q.fill_random(1); K.fill_random(2); V.fill_random(3);
        reference_attention(Q.data(), K.data(), V.data(), R.data(), dims(n, d));
        REQUIRE_OK_OR_SKIP(fn(Q.data(), K.data(), V.data(), O.data(), dims(n, d), LaunchConfig{}, nullptr));
        CompareResult r = compare_arrays(O.data(), R.data(), O.size(), tol);
        CHECK_MSG(r.ok, std::string(label) + " N=" + std::to_string(n) + " D=" + std::to_string(d) + " " + r.summary());
    }
}

TEST_CASE(cpu_seq_matches_reference_for_many_sizes) { check_full_pipeline(attention_cpu_seq, "cpu_seq"); }
TEST_CASE(cpu_omp_matches_reference_for_many_sizes) { check_full_pipeline(attention_cpu_omp, "cpu_omp"); }

TEST_CASE(cpu_omp_equals_cpu_seq) {
    const int n = 64, d = 32;
    Matrix Q(n, d), K(n, d), V(n, d), A(n, d), B(n, d);
    Q.fill_random(7); K.fill_random(8); V.fill_random(9);
    REQUIRE_OK_OR_SKIP(attention_cpu_seq(Q.data(), K.data(), V.data(), A.data(), dims(n, d), LaunchConfig{}, nullptr));
    REQUIRE_OK_OR_SKIP(attention_cpu_omp(Q.data(), K.data(), V.data(), B.data(), dims(n, d), LaunchConfig{}, nullptr));
    CHECK(compare_arrays(B.data(), A.data(), A.size(), Tolerance::from_env()).ok);
}

TEST_CASE(cpu_reports_timings) {
    const int n = 16, d = 8;
    Matrix Q(n, d), K(n, d), V(n, d), O(n, d);
    Q.fill_random(1); K.fill_random(2); V.fill_random(3);
    Timings t;
    REQUIRE_OK_OR_SKIP(attention_cpu_seq(Q.data(), K.data(), V.data(), O.data(), dims(n, d), LaunchConfig{}, &t));
    CHECK(t.total_ms >= 0.0 && t.kernel_ms >= 0.0 && t.kernel_ms <= t.total_ms + 1e-9);
}

TEST_MAIN("test_cpu_attention (étape 1)")
