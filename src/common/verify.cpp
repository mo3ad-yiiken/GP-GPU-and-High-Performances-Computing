#include "attention/verify.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace attn {

static double env_double(const char* name, double fallback) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    return (end != s && v >= 0.0) ? v : fallback;
}

Tolerance Tolerance::from_env() {
    Tolerance t;
    t.atol = env_double("ATTN_ATOL", t.atol);
    t.rtol = env_double("ATTN_RTOL", t.rtol);
    return t;
}

std::string CompareResult::summary() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s: n=%zu bad=%zu nonfinite=%zu max_abs_err=%.3e max_rel_err=%.3e first_bad=%zu",
                  ok ? "MATCH" : "MISMATCH", n, num_bad, num_nonfinite, max_abs_err, max_rel_err,
                  first_bad);
    return buf;
}

CompareResult compare_arrays(const float* got, const float* ref, size_t n, const Tolerance& tol) {
    CompareResult r;
    r.n = n;
    bool first = true;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], e = ref[i];
        if (!std::isfinite(g)) {
            ++r.num_nonfinite;
            ++r.num_bad;
            if (first) { r.first_bad = i; first = false; }
            continue;
        }
        const double abs_err = std::fabs(g - e);
        const double rel_err = abs_err / std::max(std::fabs(e), 1e-12);
        r.max_abs_err = std::max(r.max_abs_err, abs_err);
        r.max_rel_err = std::max(r.max_rel_err, rel_err);
        if (abs_err > tol.atol + tol.rtol * std::fabs(e)) {
            ++r.num_bad;
            if (first) { r.first_bad = i; first = false; }
        }
    }
    r.ok = (r.num_bad == 0);
    return r;
}

}  // namespace attn
