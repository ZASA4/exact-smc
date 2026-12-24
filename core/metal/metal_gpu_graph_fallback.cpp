#include "metal_gpu_graph_cpu.hpp"

struct esmc_gpu_graph_t {
    esmc_gpu_graph_cpu::CpuGraph cpu;
};

extern "C" esmc_status_t esmc_gpu_graph_create(
    const esmc_gpu_graph_cfg_t* cfg, const esmc_gpu_graph_layer_t* layers,
    const float* rms_final, const void* lm_head_q8, esmc_gpu_graph_t** out_graph) {
    if (!cfg || !layers || !rms_final || !lm_head_q8 || !out_graph) return ESMC_ERR_INVALID_ARG;
    if (cfg->n_layers == 0 || cfg->dim == 0 || cfg->kv_dim == 0 || cfg->ffn_dim == 0 ||
        cfg->vocab_size == 0 || cfg->max_seq_len == 0 || (cfg->dim % 32u) != 0 ||
        (cfg->ffn_dim % 32u) != 0 || cfg->n_heads == 0 || cfg->n_kv_heads == 0 ||
        (cfg->n_heads % cfg->n_kv_heads) != 0 || cfg->head_dim * cfg->n_heads != cfg->dim ||
        cfg->head_dim * cfg->n_kv_heads != cfg->kv_dim) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        const auto& s = layers[l];
        if (!s.rms_attn || !s.rms_ffn || !s.w_q_q8 || !s.w_k_q8 || !s.w_v_q8 ||
            !s.w_o_q8 || !s.w_gate_q8 || !s.w_up_q8 || !s.w_down_q8) {
            return ESMC_ERR_INVALID_ARG;
        }
    }
    auto* g = new esmc_gpu_graph_t();
    esmc_gpu_graph_cpu::init(g->cpu, *cfg, layers, rms_final, lm_head_q8);
    *out_graph = g;
    return ESMC_OK;
}

extern "C" void esmc_gpu_graph_destroy(esmc_gpu_graph_t* g) { delete g; }

extern "C" esmc_status_t esmc_gpu_graph_reset_kv(esmc_gpu_graph_t* g) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    esmc_gpu_graph_cpu::reset_kv(g->cpu);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gpu_graph_step(
    esmc_gpu_graph_t* g, const float* x, uint32_t pos,
    const uint64_t* mask_words, float* out_logits, double* out_log_z) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    return esmc_gpu_graph_cpu::step(g->cpu, x, pos, mask_words, out_logits, out_log_z);
}

extern "C" esmc_status_t esmc_gpu_graph_bench(
    esmc_gpu_graph_t* g, const float* x, uint32_t pos, const uint64_t* mask_words,
    uint32_t warmup_iters, uint32_t bench_iters, float* out_logits, double* out_log_z, double* out_avg_us) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    return esmc_gpu_graph_cpu::bench(g->cpu, x, pos, mask_words, warmup_iters, bench_iters, out_logits, out_log_z, out_avg_us);
}
