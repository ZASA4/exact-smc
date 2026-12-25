#include "metal_smc_graph_cpu.hpp"

struct esmc_smc_graph_t { esmc_smc_graph_cpu::State cpu; };

extern "C" esmc_status_t esmc_smc_graph_create(
    const esmc_smc_graph_cfg_t* cfg, const esmc_gpu_graph_layer_t* layers,
    const float* rms_final, const void* lm_head_q8, esmc_smc_graph_t** out_graph) {
    if (!esmc_smc_graph_cpu::valid_cfg(cfg) || !layers || !rms_final || !lm_head_q8 || !out_graph) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* g = new esmc_smc_graph_t();
    esmc_smc_graph_cpu::init(g->cpu, *cfg, layers, rms_final, lm_head_q8);
    *out_graph = g;
    return ESMC_OK;
}

extern "C" void esmc_smc_graph_destroy(esmc_smc_graph_t* g) { delete g; }

extern "C" esmc_status_t esmc_smc_graph_step_batch(
    esmc_smc_graph_t* g, const float* x_batch, uint32_t n_p, uint32_t pos,
    const uint64_t* mask_words, float* out_logits, float* out_logz) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    return esmc_smc_graph_cpu::step_batch(g->cpu, x_batch, n_p, pos, mask_words, out_logits, out_logz);
}

extern "C" esmc_status_t esmc_smc_graph_resample_ancestors(
    esmc_smc_graph_t* g, const uint32_t* anc, uint32_t n_p, uint64_t* out_bytes) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    return esmc_smc_graph_cpu::resample(g->cpu, anc, n_p, out_bytes);
}
