#include "exact_smc_pcec.h"

#include <cstring>

namespace {

int ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff = uint8_t(diff | uint8_t(a[i] ^ b[i]));
    return diff == 0 ? 1 : 0;
}

void m_leaf(const uint8_t leaf[32], uint8_t out[32]) {
    uint8_t msg[33];
    msg[0] = 0x00u;
    std::memcpy(msg + 1, leaf, 32);
    esmc_sha256(msg, sizeof(msg), out);
}

void m_node(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
    uint8_t msg[65];
    msg[0] = 0x01u;
    std::memcpy(msg + 1, left, 32);
    std::memcpy(msg + 33, right, 32);
    esmc_sha256(msg, sizeof(msg), out);
}

}

extern "C" esmc_status_t esmc_merkle_prove_leaf(
    const esmc_pcec_t* cert, uint8_t leaf_index, esmc_merkle_proof_t* out_proof) {
    if (!cert || !out_proof || leaf_index >= 6u) return ESMC_ERR_INVALID_ARG;
    const uint8_t* raw_leaves[6] = {
        cert->gguf_header_sha256,
        cert->semantic_policy_sha256,
        cert->smc_config_hash,
        cert->ess_resampling_trace_hash,
        cert->output_token_ids_hash,
        cert->lyapunov_state_hash
    };
    uint8_t l[6][32];
    for (int i = 0; i < 6; ++i) m_leaf(raw_leaves[i], l[i]);
    uint8_t n01[32], n23[32], n45[32], m0[32], m1[32];
    m_node(l[0], l[1], n01);
    m_node(l[2], l[3], n23);
    m_node(l[4], l[5], n45);
    m_node(n01, n23, m0);
    m_node(n45, n45, m1);

    std::memset(out_proof, 0, sizeof(*out_proof));
    out_proof->leaf_index = leaf_index;
    out_proof->path_len = 3u;
    /* Level 0 sibling */
    const uint8_t sib0 = uint8_t(leaf_index ^ 1u);
    out_proof->sibling_is_left[0] = (leaf_index & 1u) ? 1u : 0u;
    std::memcpy(out_proof->siblings[0], l[sib0], 32);
    /* Level 1 & Level 2 siblings */
    if (leaf_index < 2u) {
        out_proof->sibling_is_left[1] = 0u; std::memcpy(out_proof->siblings[1], n23, 32);
        out_proof->sibling_is_left[2] = 0u; std::memcpy(out_proof->siblings[2], m1, 32);
    } else if (leaf_index < 4u) {
        out_proof->sibling_is_left[1] = 1u; std::memcpy(out_proof->siblings[1], n01, 32);
        out_proof->sibling_is_left[2] = 0u; std::memcpy(out_proof->siblings[2], m1, 32);
    } else {
        out_proof->sibling_is_left[1] = 0u; std::memcpy(out_proof->siblings[1], n45, 32);
        out_proof->sibling_is_left[2] = 1u; std::memcpy(out_proof->siblings[2], m0, 32);
    }
    return ESMC_OK;
}

extern "C" int esmc_merkle_verify_leaf(
    const uint8_t leaf_hash[32], const uint8_t merkle_root[32], const esmc_merkle_proof_t* proof) {
    if (!leaf_hash || !merkle_root || !proof || proof->path_len == 0 || proof->path_len > 4u) {
        return 0;
    }
    uint8_t cur[32];
    m_leaf(leaf_hash, cur);
    for (uint8_t i = 0; i < proof->path_len; ++i) {
        uint8_t next[32];
        if (proof->sibling_is_left[i]) m_node(proof->siblings[i], cur, next);
        else m_node(cur, proof->siblings[i], next);
        std::memcpy(cur, next, 32);
    }
    return ct_eq32(cur, merkle_root);
}
