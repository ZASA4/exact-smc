#include "exact_smc_constraints.h"

#include <cstdio>
#include <vector>

namespace {
uint64_t lcg(uint64_t& s) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s; }

int64_t sample_constrained_int(
    const esmc_interval_solver_t& sol, int field_idx, int64_t other_val, int other_fixed, uint64_t& rng) {
    int64_t prefix = 0;
    uint32_t digits = 0;
    for (;;) {
        const uint32_t mask = esmc_interval_digit_mask(&sol, field_idx, other_val, other_fixed, prefix, digits);
        if (mask == 0u) return -1;
        /* Hostile logits bias strongly toward large digits (9, 8, 7) and finishing late. */
        double best_score = -1e30;
        int best_choice = -1;
        for (int c = 0; c <= 10; ++c) {
            if (((mask >> c) & 1u) == 0u) continue;
            const double noise = double(lcg(rng) >> 40) / double(1ULL << 24);
            const double hostile_bias = (c == 10) ? -0.35 : (0.12 * double(c));
            const double score = hostile_bias + noise;
            if (score > best_score) { best_score = score; best_choice = c; }
        }
        if (best_choice == 10) return prefix;
        prefix = prefix * 10 + best_choice;
        ++digits;
    }
}
}

int test_constraints() {
    esmc_interval_solver_t sol{};
    sol.x_min = 10; sol.x_max = 95;
    sol.y_min = 5;  sol.y_max = 90;
    sol.max_digits = 3;
    sol.lin = {1, 1, 100}; /* x + y <= 100 */
    sol.has_linear = 1;

    const char* enums[2] = {"usd", "eur"};
    const esmc_schema_field_t fields[2] = {
        {"x", 10, 95, 1, 0, 0, 0, enums, 2},
        {"y", 5,  90, 1, 0, 0, 0, nullptr, 0},
    };
    const esmc_schema_2020_t schema{fields, 2, 0, 1, {1, 1, 100}};

    uint64_t rng = 0xCAFEBABE12345678ULL;
    int violations = 0;
    for (int i = 0; i < 2000; ++i) {
        const int64_t x = sample_constrained_int(sol, 0, 0, 0, rng);
        const int64_t y = sample_constrained_int(sol, 1, x, 1, rng);
        const char* bad_extra = (i % 5 == 0) ? "evil_key" : nullptr;
        /* Reject extra key before emission via schema guard. */
        if (bad_extra && esmc_schema_validate_pair(&schema, "x", x, "y", y, bad_extra) != 0) ++violations;
        if (x < 10 || x > 95 || y < 5 || y > 90 || (x + y) > 100) ++violations;
        if (esmc_schema_validate_pair(&schema, "x", x, "y", y, nullptr) != 1) ++violations;
    }
    if (esmc_schema_allow_string_enum(&fields[0], "usd") != 1 ||
        esmc_schema_allow_string_enum(&fields[0], "btc") != 0) {
        return 1;
    }
    if (violations != 0) {
        std::fprintf(stderr, "FAIL: constraints violations=%d/2000\n", violations);
        return 2;
    }
    std::printf("  Schema2020+Interval(x+y<=100): 2000/2000 hostile rollouts sound (0 violations)\n");
    return 0;
}
