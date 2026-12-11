// =============================================================================
//  test_framework.h — mini framework de test (aucune dépendance externe).
//
//  Résultats possibles pour chaque test :
//    PASS  : test fonctionnel réussi
//    FAIL  : assertion échouée                        → code de sortie 1
//    SKIP  : fonctionnalité pas encore implémentée    → ne compte NI comme réussite NI comme échec
//
//  Code de sortie de l'exécutable : 1 s'il y a un FAIL ; 77 si tous les tests sont SKIP
//  (CTest affiche alors « Skipped », voir SKIP_RETURN_CODE) ; 0 sinon.
// =============================================================================
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace tf {

struct SkipException { std::string reason; };
struct FailException { std::string msg; };

struct TestCase { const char* name; void (*fn)(); };
inline std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
struct Registrar { Registrar(const char* n, void (*f)()) { registry().push_back({n, f}); } };

inline int run_all(const char* suite) {
    int pass = 0, fail = 0, skip = 0;
    std::printf("=== %s ===\n", suite);
    for (const TestCase& t : registry()) {
        try {
            t.fn();
            std::printf("[ PASS ] %s\n", t.name);
            ++pass;
        } catch (const SkipException& s) {
            std::printf("[ SKIP ] %s — %s\n", t.name, s.reason.c_str());
            ++skip;
        } catch (const FailException& f) {
            std::printf("[ FAIL ] %s\n         %s\n", t.name, f.msg.c_str());
            ++fail;
        } catch (const std::exception& e) {
            std::printf("[ FAIL ] %s\n         exception: %s\n", t.name, e.what());
            ++fail;
        }
    }
    std::printf("--- %s : %d passed, %d failed, %d skipped (not implemented / unavailable)\n",
                suite, pass, fail, skip);
    if (fail > 0) return 1;
    if (pass == 0 && skip > 0) return 77;
    return 0;
}

}  // namespace tf

#define TEST_CASE(name)                                                   \
    static void name();                                                   \
    static ::tf::Registrar registrar_##name(#name, name);                 \
    static void name()

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            char b_[512];                                                                  \
            std::snprintf(b_, sizeof(b_), "%s:%d: CHECK(%s)", __FILE__, __LINE__, #cond);  \
            throw ::tf::FailException{b_};                                                 \
        }                                                                                  \
    } while (0)

#define CHECK_MSG(cond, msg)                                                               \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            char b_[1024];                                                                 \
            std::snprintf(b_, sizeof(b_), "%s:%d: CHECK(%s) — %s", __FILE__, __LINE__,     \
                          #cond, std::string(msg).c_str());                                \
            throw ::tf::FailException{b_};                                                 \
        }                                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                              \
    do {                                                                                   \
        double a_ = (a), b_v = (b), t_ = (tol);                                            \
        if (!(std::fabs(a_ - b_v) <= t_)) {                                                \
            char b_[512];                                                                  \
            std::snprintf(b_, sizeof(b_), "%s:%d: |%s - %s| = %.6g > %.3g", __FILE__,      \
                          __LINE__, #a, #b, std::fabs(a_ - b_v), t_);                      \
            throw ::tf::FailException{b_};                                                 \
        }                                                                                  \
    } while (0)

#define SKIP_TEST(reason) throw ::tf::SkipException{reason}

// Saute le test si une fonction renvoie NotImplemented / NotCompiled / NoDevice ; échoue sur une
// autre erreur ; ne fait rien si Ok.
#define REQUIRE_OK_OR_SKIP(status_expr)                                                    \
    do {                                                                                   \
        ::attn::Status st_ = (status_expr);                                                \
        if (st_ == ::attn::Status::NotImplemented) SKIP_TEST("TODO : pas encore implémenté"); \
        if (st_ == ::attn::Status::NotCompiled) SKIP_TEST("backend CUDA non compilé");     \
        if (st_ == ::attn::Status::NoDevice) SKIP_TEST("aucun GPU NVIDIA disponible");     \
        CHECK_MSG(st_ == ::attn::Status::Ok, std::string("status = ") + ::attn::to_string(st_)); \
    } while (0)

#define TEST_MAIN(suite) \
    int main() { return ::tf::run_all(suite); }
