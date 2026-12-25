#include "exact_smc_constraints.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace {

int64_t pow10_clamped(uint32_t e) {
    int64_t p = 1;
    for (uint32_t i = 0; i < e; ++i) {
        if (p > std::numeric_limits<int64_t>::max() / 10) return std::numeric_limits<int64_t>::max() / 10;
        p *= 10;
    }
    return p;
}

bool intervals_overlap(int64_t a_lo, int64_t a_hi, int64_t b_lo, int64_t b_hi) {
    return a_lo <= b_hi && b_lo <= a_hi;
}

bool linear_feasible(
    const esmc_linear_constraint_t& lin, int field_idx,
    int64_t lo, int64_t hi, int64_t other_lo, int64_t other_hi) {
    const __int128 a = field_idx == 0 ? __int128(lin.coeff_a) : __int128(lin.coeff_b);
    const __int128 b = field_idx == 0 ? __int128(lin.coeff_b) : __int128(lin.coeff_a);
    const __int128 min_ax = (a >= 0) ? (a * __int128(lo)) : (a * __int128(hi));
    const __int128 min_by = (b >= 0) ? (b * __int128(other_lo)) : (b * __int128(other_hi));
    return (min_ax + min_by) <= __int128(lin.rhs_c);
}

}

extern "C" void esmc_digit_reachable_interval(
    int64_t prefix_val, uint32_t rem_digits, int64_t* out_lo, int64_t* out_hi) {
    if (!out_lo || !out_hi) return;
    if (prefix_val < 0) prefix_val = 0;
    /* Stopping right now yields prefix_val; appending up to rem_digits 9s yields hi. */
    const int64_t p10 = pow10_clamped(rem_digits);
    *out_lo = prefix_val;
    if (prefix_val > (std::numeric_limits<int64_t>::max() - (p10 - 1)) / p10) {
        *out_hi = std::numeric_limits<int64_t>::max();
    } else {
        *out_hi = prefix_val * p10 + (p10 - 1);
    }
}

extern "C" int esmc_interval_allow_digit(
    const esmc_interval_solver_t* solver, int field_idx,
    int64_t other_fixed_val, int other_is_fixed,
    int64_t prefix_val, uint32_t digits_emitted, int digit) {
    if (!solver || digit < 0 || digit > 9 || (field_idx != 0 && field_idx != 1)) return 0;
    if (digits_emitted >= solver->max_digits) return 0;
    /* Disallow leading zeros like "05". */
    if (digits_emitted == 1u && prefix_val == 0) return 0;
    if (prefix_val > (std::numeric_limits<int64_t>::max() - digit) / 10) return 0;
    const int64_t next_prefix = prefix_val * 10 + digit;
    const uint32_t rem = solver->max_digits - digits_emitted - 1u;

    const int64_t f_lo = field_idx == 0 ? solver->x_min : solver->y_min;
    const int64_t f_hi = field_idx == 0 ? solver->x_max : solver->y_max;
    const int64_t o_lo = other_is_fixed ? other_fixed_val : (field_idx == 0 ? solver->y_min : solver->x_min);
    const int64_t o_hi = other_is_fixed ? other_fixed_val : (field_idx == 0 ? solver->y_max : solver->x_max);

    /* Disallow leading zeros like "05": a leading 0 can only complete as the single digit 0. */
    const uint32_t max_k = (digits_emitted == 0u && digit == 0) ? 0u : rem;
    bool ok = false;
    for (uint32_t k = 0; k <= max_k; ++k) {
        int64_t lo = 0, hi = 0;
        const int64_t p10 = pow10_clamped(k);
        if (next_prefix > std::numeric_limits<int64_t>::max() / p10) continue;
        lo = next_prefix * p10;
        hi = (lo > std::numeric_limits<int64_t>::max() - (p10 - 1))
                 ? std::numeric_limits<int64_t>::max()
                 : (lo + (p10 - 1));
        if (!intervals_overlap(lo, hi, f_lo, f_hi)) continue;
        const int64_t clo = std::max(lo, f_lo);
        const int64_t chi = std::min(hi, f_hi);
        if (!solver->has_linear || linear_feasible(solver->lin, field_idx, clo, chi, o_lo, o_hi)) {
            ok = true;
            break;
        }
    }
    return ok ? 1 : 0;
}

extern "C" uint32_t esmc_interval_digit_mask(
    const esmc_interval_solver_t* solver, int field_idx,
    int64_t other_fixed_val, int other_is_fixed,
    int64_t prefix_val, uint32_t digits_emitted) {
    if (!solver) return 0u;
    uint32_t mask = 0u;
    for (int d = 0; d <= 9; ++d) {
        if (esmc_interval_allow_digit(solver, field_idx, other_fixed_val, other_is_fixed,
                                      prefix_val, digits_emitted, d)) {
            mask |= (1u << uint32_t(d));
        }
    }
    if (digits_emitted > 0u) {
        const int64_t f_lo = field_idx == 0 ? solver->x_min : solver->y_min;
        const int64_t f_hi = field_idx == 0 ? solver->x_max : solver->y_max;
        const int64_t o_lo = other_is_fixed ? other_fixed_val : (field_idx == 0 ? solver->y_min : solver->x_min);
        const int64_t o_hi = other_is_fixed ? other_fixed_val : (field_idx == 0 ? solver->y_max : solver->x_max);
        if (prefix_val >= f_lo && prefix_val <= f_hi &&
            (!solver->has_linear || linear_feasible(solver->lin, field_idx, prefix_val, prefix_val, o_lo, o_hi))) {
            mask |= (1u << 10u);
        }
    }
    return mask;
}

extern "C" int esmc_schema_allow_string_enum(const esmc_schema_field_t* field, const char* candidate) {
    if (!field || !candidate) return 0;
    if (!field->enum_vals || field->n_enum == 0) return 1;
    for (size_t i = 0; i < field->n_enum; ++i) {
        if (field->enum_vals[i] && std::strcmp(field->enum_vals[i], candidate) == 0) return 1;
    }
    return 0;
}

extern "C" int esmc_schema_allow_string_len(const esmc_schema_field_t* field, size_t len) {
    if (!field) return 0;
    if (len < field->min_len) return 0;
    if (field->max_len > 0 && len > field->max_len) return 0;
    return 1;
}

extern "C" int esmc_schema_validate_pair(
    const esmc_schema_2020_t* schema,
    const char* key_x, int64_t val_x,
    const char* key_y, int64_t val_y,
    const char* extra_key) {
    if (!schema || !schema->fields) return 0;
    if (extra_key && extra_key[0] != '\0' && !schema->additional_properties_allowed) return 0;
    int found_x = 0, found_y = 0;
    for (size_t i = 0; i < schema->n_fields; ++i) {
        const auto& f = schema->fields[i];
        if (key_x && std::strcmp(f.key, key_x) == 0) {
            if (val_x < f.min_val || val_x > f.max_val) return 0;
            found_x = 1;
        } else if (key_y && std::strcmp(f.key, key_y) == 0) {
            if (val_y < f.min_val || val_y > f.max_val) return 0;
            found_y = 1;
        } else if (f.required) {
            return 0;
        }
    }
    if (!found_x || !found_y) return 0;
    if (schema->has_linear) {
        const __int128 lhs = __int128(schema->linear.coeff_a) * __int128(val_x) +
                             __int128(schema->linear.coeff_b) * __int128(val_y);
        if (lhs > __int128(schema->linear.rhs_c)) return 0;
    }
    return 1;
}
