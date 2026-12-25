#ifndef EXACT_SMC_CONSTRAINTS_H
#define EXACT_SMC_CONSTRAINTS_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_linear_constraint_t {
    int64_t coeff_a;
    int64_t coeff_b;
    int64_t rhs_c; /* a * x + b * y <= c */
} esmc_linear_constraint_t;

typedef struct esmc_interval_solver_t {
    int64_t x_min;
    int64_t x_max;
    int64_t y_min;
    int64_t y_max;
    uint32_t max_digits;
    esmc_linear_constraint_t lin;
    int has_linear;
} esmc_interval_solver_t;

typedef struct esmc_schema_field_t {
    char key[32];
    int64_t min_val;
    int64_t max_val;
    int required;
    int is_string;
    uint32_t min_len;
    uint32_t max_len;
    const char* const* enum_vals;
    size_t n_enum;
} esmc_schema_field_t;

typedef struct esmc_schema_2020_t {
    const esmc_schema_field_t* fields;
    size_t n_fields;
    int additional_properties_allowed;
    int has_linear;
    esmc_linear_constraint_t linear;
} esmc_schema_2020_t;

/* Given prefix of non-negative decimal integer x, computes reachable [lo, hi] with <= rem_digits left. */
void esmc_digit_reachable_interval(
    int64_t prefix_val,
    uint32_t rem_digits,
    int64_t* out_lo,
    int64_t* out_hi);

/* Returns 1 iff appending `digit` (0..9) to `prefix_val` keeps [min_val, max_val] & linear constraint satisfiable. */
int esmc_interval_allow_digit(
    const esmc_interval_solver_t* solver,
    int field_idx, /* 0 = x, 1 = y */
    int64_t other_fixed_val,
    int other_is_fixed,
    int64_t prefix_val,
    uint32_t digits_emitted,
    int digit);

/* Builds a 10-bit allowed digit mask (bit d=0..9) and bit 10 = allow finish/delimiter. */
uint32_t esmc_interval_digit_mask(
    const esmc_interval_solver_t* solver,
    int field_idx,
    int64_t other_fixed_val,
    int other_is_fixed,
    int64_t prefix_val,
    uint32_t digits_emitted);

/* Validates a complete JSON-Schema Draft-2020-12 candidate key/int/string record. */
int esmc_schema_validate_pair(
    const esmc_schema_2020_t* schema,
    const char* key_x, int64_t val_x,
    const char* key_y, int64_t val_y,
    const char* extra_key);

int esmc_schema_allow_string_enum(
    const esmc_schema_field_t* field,
    const char* candidate);

int esmc_schema_allow_string_len(
    const esmc_schema_field_t* field,
    size_t len);

#ifdef __cplusplus
}
#endif

#endif
