#ifndef EXACT_SMC_MODEL_INTERNAL_HPP
#define EXACT_SMC_MODEL_INTERNAL_HPP

#include "exact_smc_transformer.h"

#include <unordered_map>
#include <vector>

struct esmc_layer_weights_t {
    esmc_gguf_tensor_info_t attn_norm;
    esmc_gguf_tensor_info_t wq;
    esmc_gguf_tensor_info_t wk;
    esmc_gguf_tensor_info_t wv;
    esmc_gguf_tensor_info_t wo;
    esmc_gguf_tensor_info_t ffn_norm;
    esmc_gguf_tensor_info_t w_gate;
    esmc_gguf_tensor_info_t w_up;
    esmc_gguf_tensor_info_t w_down;
};

struct esmc_transformer_t {
    esmc_model_config_t cfg{};
    esmc_gguf_tensor_info_t tok_embd{};
    esmc_gguf_tensor_info_t out_norm{};
    esmc_gguf_tensor_info_t out_proj{};
    std::vector<esmc_layer_weights_t> layers;
    std::vector<esmc_kv_pool_t*> kv_pools;
    std::unordered_map<uint32_t, std::vector<uint32_t>> seq_map;
    uint32_t next_seq_id = 1;

    ~esmc_transformer_t() {
        for (auto* p : kv_pools) {
            if (p != nullptr) esmc_kv_pool_destroy(p);
        }
    }
};

esmc_status_t esmc_matvec_dispatch(
    const esmc_gguf_tensor_info_t& t, const float* x, float* y, size_t rows, size_t cols);

esmc_status_t esmc_gemm_dispatch(
    const esmc_gguf_tensor_info_t& t, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols);

esmc_status_t esmc_gqa_attention_step(
    esmc_kv_pool_t* kv_pool,
    uint32_t seq_id,
    uint32_t pos,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* q,
    float* out_attn);

#endif
