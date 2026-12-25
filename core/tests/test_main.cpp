#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

extern "C" const char* esmc_build_platform(void);
int test_abi_introspection();
int test_smc_convergence();
int test_kv_cache();
int test_kv_quant();
int test_scheduler();
int test_semantic();
int test_grammar();
int test_trie_mask();
int test_gguf();
int test_transformer();
int test_memory();
int test_gemv_mt();
int test_metal();
int test_kquants_tok();
int test_pcec();
int test_ed25519();
int test_flash_decode();
int test_gemm_batch();
int test_twisted_smc();
int test_speculative_smc();
int test_tree_spec();
int test_batched_model();
int test_multi_arch();
int test_extra_quants_resident();
int test_gpu_graph();
int test_ternary();
int test_chunked_prefill();
int test_adaptive_smc();
int test_kv_swap();
int test_metrics();
int test_iq_quants();
int test_gguf_ext();
int test_moe();
int test_formal_smc();
int test_constraints();
int test_arena();
int test_replay();
int test_diff_fuzz();

struct TestCase {
    std::string name;
    std::function<int()> fn;
};

static std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

void register_test(const char* name, std::function<int()> fn) {
    registry().push_back({name, std::move(fn)});
}

static int test_build_platform_nonempty() {
    const char* plat = esmc_build_platform();
    if (plat == nullptr || std::strlen(plat) == 0) {
        std::fprintf(stderr, "FAIL: esmc_build_platform returned empty string\n");
        return 1;
    }
    return 0;
}

int main() {
    register_test("core/build_platform_nonempty", test_build_platform_nonempty);
    register_test("abi/introspection_multithreaded", test_abi_introspection);
    register_test("smc/convergence_and_stability", test_smc_convergence);
    register_test("kv/zero_copy_cow_and_simd", test_kv_cache);
    register_test("kv/quant_paged_attention_sinks", test_kv_quant);
    register_test("kv/continuous_radix_scheduler", test_scheduler);
    register_test("semantic/env_bitmask_and_soundness", test_semantic);
    register_test("semantic/ebnf_cfg_incremental", test_grammar);
    register_test("semantic/utf8_trie_mask_128k", test_trie_mask);
    register_test("gguf/mmap_fuzz_and_quant_gemv", test_gguf);
    register_test("model/quant_transformer_kv_parity", test_transformer);
    register_test("memory/lyapunov_10k_stability", test_memory);
    register_test("gguf/gemv_mt_neon_parity", test_gemv_mt);
    register_test("metal/unified_memory_gemv_parity", test_metal);
    register_test("gguf/kquants_and_tokenizer", test_kquants_tok);
    register_test("pcec/sha256_merkle_tamper", test_pcec);
    register_test("crypto/ed25519_rfc8032_and_tamper", test_ed25519);
    register_test("kv/flash_decode_shared_prefix", test_flash_decode);
    register_test("gemm/batched_multi_particle_parity", test_gemm_batch);
    register_test("smc/twisted_unbiased_telescoping", test_twisted_smc);
    register_test("smc/speculative_exact_rejection", test_speculative_smc);
    register_test("smc/tree_topology_speculative", test_tree_spec);
    register_test("model/batched_q4_k_m_decode", test_batched_model);
    register_test("model/multi_arch_llama_qwen_gemma_mla", test_multi_arch);
    register_test("gguf_metal/extra_quants_resident_1cmdbuf", test_extra_quants_resident);
    register_test("metal/gpu_graph_4layer_zero_sync", test_gpu_graph);
    register_test("bitnet/ternary_tq1_tq2_lut_metal", test_ternary);
    register_test("prefill/sarathi_chunked_mixed_batch", test_chunked_prefill);
    register_test("smc/anytime_adaptive_n_cow", test_adaptive_smc);
    register_test("kv/nvme_sha256_swap_tier", test_kv_swap);
    register_test("obs/lockfree_metrics_ring", test_metrics);
    register_test("gguf/iq_quants_q2k_q3k_iq4xs", test_iq_quants);
    register_test("gguf/sharded_rope_byte_bpe", test_gguf_ext);
    register_test("model/moe_topk_and_sliding_window", test_moe);
    register_test("smc/del_moral_and_bfs_pruning", test_formal_smc);
    register_test("semantic/json_schema_interval_solver", test_constraints);
    register_test("core/decode_arena_bounds_and_align", test_arena);
    register_test("pcec/deterministic_forensic_replay", test_replay);
    register_test("formal/diff_fuzz_20000_cases", test_diff_fuzz);

    int failed = 0;
    for (const auto& tc : registry()) {
        const int rc = tc.fn();
        if (rc != 0) {
            std::fprintf(stderr, "[FAIL] %s (rc=%d)\n", tc.name.c_str(), rc);
            ++failed;
        } else {
            std::printf("[PASS] %s\n", tc.name.c_str());
        }
    }
    std::printf("TOTAL: %zu passed=%zu failed=%d\n",
                registry().size(), registry().size() - static_cast<size_t>(failed), failed);
    return failed == 0 ? 0 : 1;
}
