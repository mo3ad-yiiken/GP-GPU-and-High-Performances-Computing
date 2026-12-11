// Tests FONCTIONNELS de l'infrastructure : dimensions, structures, tolérances, RNG, registre.
#include <cmath>
#include <cstdlib>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "attention/common.h"
#include "attention/cuda_attention.h"
#include "attention/matrix.h"
#include "attention/registry.h"
#include "attention/verify.h"
#include "test_framework.h"

using namespace attn;

TEST_CASE(dims_validation) {
    AttentionDims d;
    CHECK(!d.is_valid());  // 0 × 0
    d.seq_len = 4; d.head_dim = 0;
    CHECK(!d.is_valid());
    d.head_dim = 8;
    CHECK(d.is_valid());
    d.heads = 2;
    CHECK(!d.is_valid());  // multi-head pas encore supporté
    d.heads = 1; d.batch = 3;
    CHECK(!d.is_valid());
    d.batch = 1; d.seq_len = -5;
    CHECK(!d.is_valid());
}

TEST_CASE(dims_derived_quantities) {
    AttentionDims d; d.seq_len = 1000; d.head_dim = 64;
    CHECK(d.qkv_elems() == 64000u);
    CHECK(d.scores_elems() == 1000000u);
    CHECK_NEAR(d.scale(), 0.125, 1e-9);
    CHECK_NEAR(d.flops_matmul(), 4.0 * 1000 * 1000 * 64, 1.0);
    CHECK_NEAR(d.flops(), d.flops_matmul() + 5.0 * 1e6, 1.0);
    // pas de débordement 32 bits pour N = 100000
    AttentionDims big; big.seq_len = 100000; big.head_dim = 64;
    CHECK(big.scores_elems() == 10000000000ull);
}

TEST_CASE(launch_config_validation) {
    LaunchConfig c;
    CHECK(c.is_valid());
    for (int t : {8, 16, 32}) { c.tile = t; CHECK(c.is_valid()); }
    c.tile = 12; CHECK(!c.is_valid());
    c.tile = 16;
    for (int th : {32, 64, 128, 256, 512, 1024}) { c.threads = th; CHECK(c.is_valid()); }
    for (int th : {0, 16, 100, 2048}) { c.threads = th; CHECK(!c.is_valid()); }
}

TEST_CASE(validate_args_catches_null_and_bad_dims) {
    float x[4] = {0};
    AttentionDims d; d.seq_len = 2; d.head_dim = 2;
    LaunchConfig c;
    CHECK(validate_args(x, x, x, x, d, c) == Status::Ok);
    CHECK(validate_args(nullptr, x, x, x, d, c) == Status::InvalidArgument);
    CHECK(validate_args(x, x, x, nullptr, d, c) == Status::InvalidArgument);
    d.seq_len = 0;
    CHECK(validate_args(x, x, x, x, d, c) == Status::InvalidArgument);
}

TEST_CASE(matrix_basic_structure) {
    Matrix m(3, 5, 2.0f);
    CHECK(m.rows() == 3 && m.cols() == 5 && m.size() == 15);
    CHECK(m(2, 4) == 2.0f);
    m(1, 2) = 7.0f;
    CHECK(m.data()[1 * 5 + 2] == 7.0f);  // row-major
    m.fill(0.0f);
    CHECK(m(1, 2) == 0.0f);
    Matrix empty;
    CHECK(empty.size() == 0);
}

TEST_CASE(matrix_random_is_deterministic_and_in_range) {
    Matrix a(16, 16), b(16, 16), c(16, 16);
    a.fill_random(42); b.fill_random(42); c.fill_random(43);
    bool same = true, differs = false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a.data()[i] != b.data()[i]) same = false;
        if (a.data()[i] != c.data()[i]) differs = true;
        CHECK(a.data()[i] >= -1.0f && a.data()[i] < 1.0f);
    }
    CHECK(same);
    CHECK(differs);
}

TEST_CASE(compare_detects_mismatch_nan_and_respects_tolerance) {
    const float ref[4] = {1.f, 2.f, 3.f, 4.f};
    float got[4] = {1.f, 2.f, 3.f, 4.f};
    Tolerance tol; tol.atol = 1e-5; tol.rtol = 1e-4;
    CHECK(compare_arrays(got, ref, 4, tol).ok);

    got[2] = 3.0f + 2e-4f;   // erreur relative 6.7e-5 : sous rtol
    CHECK(compare_arrays(got, ref, 4, tol).ok);
    got[2] = 3.0f + 1e-2f;   // au-dessus
    CompareResult r = compare_arrays(got, ref, 4, tol);
    CHECK(!r.ok && r.num_bad == 1 && r.first_bad == 2);
    CHECK_NEAR(r.max_abs_err, 1e-2, 1e-6);

    Tolerance loose; loose.atol = 0.1; loose.rtol = 0.0;   // tolérance configurable
    CHECK(compare_arrays(got, ref, 4, loose).ok);

    got[2] = 3.f; got[0] = std::numeric_limits<float>::quiet_NaN();
    r = compare_arrays(got, ref, 4, loose);
    CHECK(!r.ok && r.num_nonfinite == 1);
    got[0] = std::numeric_limits<float>::infinity();
    CHECK(!compare_arrays(got, ref, 4, loose).ok);
}

TEST_CASE(tolerance_from_environment) {
    setenv("ATTN_ATOL", "0.5", 1);
    setenv("ATTN_RTOL", "0.25", 1);
    Tolerance t = Tolerance::from_env();
    CHECK_NEAR(t.atol, 0.5, 1e-12);
    CHECK_NEAR(t.rtol, 0.25, 1e-12);
    setenv("ATTN_ATOL", "garbage", 1);
    unsetenv("ATTN_RTOL");
    t = Tolerance::from_env();
    CHECK_NEAR(t.atol, 1e-5, 1e-15);   // valeur invalide → défaut
    CHECK_NEAR(t.rtol, 1e-4, 1e-15);
    unsetenv("ATTN_ATOL");
}

TEST_CASE(registry_is_consistent) {
    const auto& impls = all_implementations();
    CHECK(impls.size() == 9);
    std::set<std::string> names;
    for (const ImplInfo& i : impls) {
        CHECK(i.fn != nullptr);
        CHECK(i.step >= 1 && i.step <= 5);
        CHECK(names.insert(i.name).second);   // noms uniques
        CHECK(find_implementation(i.name) == &i);
    }
    CHECK(find_implementation("does_not_exist") == nullptr);
    CHECK(find_implementation("cpu_seq") != nullptr);
}

TEST_CASE(all_implementations_reject_invalid_arguments) {
    const auto& impls = all_implementations();
    float buf[16] = {0};
    for (const ImplInfo& i : impls) {
        AttentionDims bad; bad.seq_len = 0; bad.head_dim = 4;
        LaunchConfig cfg;
        Status s = i.fn(buf, buf, buf, buf, bad, cfg, nullptr);
        if (s == Status::NotCompiled) continue;   // stub CUDA : rien à vérifier
        CHECK_MSG(s == Status::InvalidArgument, std::string(i.name) + " -> " + to_string(s));
        AttentionDims ok; ok.seq_len = 4; ok.head_dim = 4;
        s = i.fn(nullptr, buf, buf, buf, ok, cfg, nullptr);
        CHECK_MSG(s == Status::InvalidArgument, std::string(i.name) + " (nullptr) -> " + to_string(s));
        LaunchConfig badcfg; badcfg.tile = 7;
        s = i.fn(buf, buf, buf, buf, ok, badcfg, nullptr);
        CHECK_MSG(s == Status::InvalidArgument, std::string(i.name) + " (tile) -> " + to_string(s));
    }
}

TEST_CASE(cuda_backend_flag_is_coherent_with_registry) {
    // Si CUDA n'est pas compilé, TOUTES les versions CUDA doivent renvoyer NotCompiled.
    if (cuda_is_compiled()) SKIP_TEST("CUDA compilé : cas couvert par test_cuda_attention");
    for (const ImplInfo& i : all_implementations())
        if (i.backend == Backend::CUDA)
            CHECK(probe_implementation(i) == ImplState::NotCompiled);
}

TEST_MAIN("test_common")
