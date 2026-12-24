#include "exact_smc_arch.h"
#include "exact_smc_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void push_f32(std::vector<uint8_t>& b, float v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void push_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    push_str(b, k); push_u32(b, 8u); push_str(b, v);
}
void push_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    push_str(b, k); push_u32(b, 4u); push_u32(b, v);
}
void push_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
    push_str(b, k); push_u32(b, 6u); push_f32(b, v);
}

std::vector<uint8_t> make_arch_gguf(const std::string& arch, uint32_t lora_rank, float softcap) {
    std::vector<uint8_t> b;
    const bool has_sc = softcap > 0.0f;
    const bool has_lora = lora_rank > 0u;
    const uint64_t n_kv = 6u + (has_sc ? 2u : 0u) + (has_lora ? 1u : 0u);
    push_u32(b, ESMC_GGUF_MAGIC);
    push_u32(b, ESMC_GGUF_VERSION_3);
    push_u64(b, 1u);
    push_u64(b, n_kv);
    push_kv_str(b, "general.architecture", arch);
    push_kv_u32(b, arch + ".embedding_length", 256u);
    push_kv_u32(b, arch + ".attention.head_count", 8u);
    push_kv_u32(b, arch + ".attention.head_count_kv", has_lora ? 8u : 2u);
    push_kv_u32(b, arch + ".feed_forward_length", 512u);
    push_kv_f32(b, arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
    if (has_lora) push_kv_u32(b, arch + ".attention.kv_lora_rank", lora_rank);
    if (has_sc) {
        push_kv_f32(b, arch + ".attn_logit_softcapping", softcap);
        push_kv_f32(b, arch + ".final_logit_softcapping", 30.0f);
    }
    push_str(b, "output_norm.weight");
    push_u32(b, 1u);
    push_u64(b, 8u);
    push_u32(b, ESMC_GGML_F32);
    push_u64(b, 0u);
    while ((b.size() % 32u) != 0u) b.push_back(0u);
    for (int i = 0; i < 8; ++i) push_f32(b, 1.0f);
    return b;
}

}

int test_multi_arch() {
    struct Spec { const char* name; esmc_model_arch_t arch; uint32_t lora; float sc; };
    const Spec specs[4] = {
        {"llama", ESMC_ARCH_LLAMA, 0u, 0.0f},
        {"qwen2", ESMC_ARCH_QWEN2, 0u, 0.0f},
        {"gemma2", ESMC_ARCH_GEMMA2, 0u, 50.0f},
        {"deepseek2", ESMC_ARCH_DEEPSEEK2, 64u, 0.0f}
    };

    double max_err = 0.0;
    double mla_ratio = 0.0;
    for (const auto& sp : specs) {
        const auto buf = make_arch_gguf(sp.name, sp.lora, sp.sc);
        esmc_gguf_t* g = nullptr;
        if (esmc_gguf_open_buffer(buf.data(), buf.size(), &g) != ESMC_OK) return 1;
        esmc_arch_config_t cfg{};
        if (esmc_arch_detect_from_gguf(g, &cfg) != ESMC_OK) { esmc_gguf_close(g); return 2; }
        esmc_gguf_close(g);
        if (cfg.arch != sp.arch || std::strcmp(esmc_arch_name(cfg.arch), sp.name) != 0) return 3;

        if (sp.arch == ESMC_ARCH_QWEN2) {
            if (!cfg.has_qkv_bias) return 4;
            float q[4] = {1, 2, 3, 4}, k[2] = {5, 6}, v[2] = {7, 8};
            const float bq[4] = {0.5f, -0.5f, 1.0f, -1.0f}, bk[2] = {0.25f, 0.75f}, bv[2] = {-0.25f, 0.5f};
            esmc_arch_qkv_add_bias(q, k, v, bq, bk, bv, 4, 2);
            max_err = std::max(max_err, std::fabs(double(q[0] - 1.5f)));
            max_err = std::max(max_err, std::fabs(double(k[1] - 6.75f)));
        } else if (sp.arch == ESMC_ARCH_GEMMA2) {
            if (!cfg.rms_add_one || !cfg.use_geglu || cfg.attn_logit_softcap != 50.0f) return 5;
            const float x[4] = {1, -1, 2, -2}, w[4] = {0.2f, 0.3f, -0.1f, 0.5f};
            float out[4]{};
            esmc_arch_rmsnorm(&cfg, x, w, out, 4);
            const float inv = 1.0f / std::sqrt(2.5f + cfg.rms_eps);
            max_err = std::max(max_err, std::fabs(double(out[0] - x[0] * inv * (1.0f + w[0]))));
            float lg[2] = {100.0f, -100.0f};
            esmc_arch_softcap(lg, 2, 30.0f);
            max_err = std::max(max_err, std::fabs(double(lg[0] - 30.0f * std::tanh(100.0f / 30.0f))));
            const float gt[2] = {1.0f, -1.0f}, up[2] = {2.0f, 3.0f};
            float gg[2]{};
            esmc_arch_geglu(gt, up, gg, 2);
            const float exp0 = 0.5f * 1.0f * (1.0f + std::tanh(0.7978845608f * 1.044715f)) * 2.0f;
            max_err = std::max(max_err, std::fabs(double(gg[0] - exp0)));
        } else if (sp.arch == ESMC_ARCH_DEEPSEEK2) {
            // Test MLA latent compression: dim=256, n_heads=8, n_kv_heads=8, head_dim=32 -> 2*kv_dim=512, rank=64 => 8x!
            const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
            std::vector<float> x(cfg.dim, 0.05f), q(cfg.dim, 0.1f);
            std::vector<float> w_dkv(size_t(cfg.kv_lora_rank) * cfg.dim, 0.01f);
            std::vector<float> w_uk(size_t(kv_dim) * cfg.kv_lora_rank, 0.02f);
            std::vector<float> w_uv(size_t(kv_dim) * cfg.kv_lora_rank, 0.03f);
            std::vector<float> cache(4u * cfg.kv_lora_rank, 0.0f), out(cfg.dim, 0.0f);
            if (esmc_arch_mla_compress_and_attend(&cfg, x.data(), q.data(), w_dkv.data(), w_uk.data(),
                                                  w_uv.data(), cache.data(), 0u, out.data(), &mla_ratio) != ESMC_OK) return 6;
            if (mla_ratio < 4.0) return 7;
            // With single token pos=0, attention output must equal V_0 = W_uv * (W_dkv * x).
            const float exp_c = float(cfg.dim) * 0.01f * 0.05f;
            const float exp_v = float(cfg.kv_lora_rank) * 0.03f * exp_c;
            for (float val : out) max_err = std::max(max_err, std::fabs(double(val - exp_v)));
        }
    }
    if (max_err > 1e-4) { std::fprintf(stderr, "FAIL: multi_arch err=%.3e\n", max_err); return 8; }
    std::printf("  MultiArch(llama,qwen2,gemma2,deepseek2-MLA): err=%.2e mla_ratio=%.1fx\n", max_err, mla_ratio);
    return 0;
}
