// Valide l'ORACLE (double précision) sur des cas calculés à la main / propriétés mathématiques.
// FONCTIONNEL. Si l'oracle est faux, tous les autres tests numériques sont sans valeur.
#include <cmath>
#include <vector>

#include "attention/common.h"
#include "attention/matrix.h"
#include "attention/reference.h"
#include "attention/verify.h"
#include "test_framework.h"

using namespace attn;

static AttentionDims dims(int n, int d) { AttentionDims x; x.seq_len = n; x.head_dim = d; return x; }

TEST_CASE(oracle_uniform_attention_gives_mean_of_V) {
    // Q = K = 0  → scores nuls → softmax uniforme → O[i] = moyenne des lignes de V.
    // V = [[1,2],[3,4]]  →  O = [[2,3],[2,3]]
    const float Q[4] = {0, 0, 0, 0}, K[4] = {0, 0, 0, 0}, V[4] = {1, 2, 3, 4};
    float O[4];
    reference_attention(Q, K, V, O, dims(2, 2));
    const float expect[4] = {2, 3, 2, 3};
    CHECK(compare_arrays(O, expect, 4, Tolerance{1e-6, 1e-6}).ok);
}

TEST_CASE(oracle_hand_computed_two_tokens) {
    // N=2, D=1 : Q=[[1],[0]]  K=[[1],[0]]  V=[[10],[20]]   scale = 1/sqrt(1) = 1
    // ligne 0 : scores [1, 0] → softmax = [e/(e+1), 1/(e+1)] → O0 = (10e + 20)/(e+1)
    // ligne 1 : scores [0, 0] → [0.5, 0.5]                    → O1 = 15
    const float Q[2] = {1, 0}, K[2] = {1, 0}, V[2] = {10, 20};
    float O[2];
    reference_attention(Q, K, V, O, dims(2, 1));
    const double e = std::exp(1.0);
    CHECK_NEAR(O[0], (10 * e + 20) / (e + 1), 1e-5);
    CHECK_NEAR(O[1], 15.0, 1e-6);
}

TEST_CASE(oracle_rows_of_P_sum_to_one) {
    // V = 1 partout  ⇒  O = P·1 = somme des lignes de P = 1.
    for (auto nd : {std::pair<int, int>{1, 1}, {7, 5}, {33, 16}, {64, 31}}) {
        const int n = nd.first, d = nd.second;
        Matrix Q(n, d), K(n, d), V(n, d, 1.0f), O(n, d);
        Q.fill_random(1); K.fill_random(2);
        reference_attention(Q.data(), K.data(), V.data(), O.data(), dims(n, d));
        for (size_t i = 0; i < O.size(); ++i) CHECK_NEAR(O.data()[i], 1.0, 1e-6);
    }
}

TEST_CASE(oracle_is_numerically_stable_with_huge_scores) {
    // Scores de l'ordre de 1e3 : un softmax non stabilisé donnerait inf/NaN.
    const int n = 3, d = 2;
    const float Q[6] = {30, 0, 0, 30, -30, -30}, V[6] = {1, 2, 3, 4, 5, 6};
    float O[6];
    reference_attention(Q, Q, V, O, dims(n, d));   // K = Q : attention « one-hot » sur soi-même
    for (int i = 0; i < 6; ++i) CHECK(std::isfinite(O[i]));
    CHECK(compare_arrays(O, V, 6, Tolerance{1e-5, 1e-5}).ok);   // chaque ligne retrouve sa propre V
}

TEST_CASE(oracle_single_token_returns_V) {
    const float Q[3] = {1, 2, 3}, K[3] = {-1, 5, 2}, V[3] = {7, 8, 9};
    float O[3];
    reference_attention(Q, K, V, O, dims(1, 3));
    CHECK(compare_arrays(O, V, 3, Tolerance{1e-6, 1e-6}).ok);   // softmax d'un seul élément = 1
}

TEST_MAIN("test_reference_oracle")
