UNAME_S := $(shell uname -s)

CXX      ?= c++
BUILD    := build
INCLUDES := -Icore/include

BASE_FLAGS := -std=c++20 -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wnull-dereference -pthread $(INCLUDES)
REL_FLAGS  := $(BASE_FLAGS) -O3
ASAN_FLAGS := $(BASE_FLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
TSAN_FLAGS := $(BASE_FLAGS) -O1 -g -fsanitize=thread

ifeq ($(UNAME_S),Darwin)
  LIB_EXT     := dylib
  SHARED_FLAG := -dynamiclib -install_name @rpath/libexact_smc.dylib
  RPATH_FLAG  := -Wl,-rpath,@executable_path
  METAL_OBJ   := $(BUILD)/metal_ctx.o $(BUILD)/metal_gemv.o $(BUILD)/metal_gemm.o $(BUILD)/metal_fused.o $(BUILD)/metal_mma.o $(BUILD)/metal_resident_decode.o $(BUILD)/metal_flash.o $(BUILD)/metal_gpu_graph.o $(BUILD)/metal_smc_graph.o $(BUILD)/metal_ternary.o
  METAL_LINK  := $(METAL_OBJ) -framework Metal -framework Foundation
  REL_METAL_SRC :=
else
  LIB_EXT     := so
  SHARED_FLAG := -shared
  RPATH_FLAG  := -Wl,-rpath,'$$ORIGIN'
  METAL_OBJ   :=
  METAL_LINK  :=
  REL_METAL_SRC := core/metal/metal_fallback.cpp core/metal/metal_fused_fallback.cpp core/metal/metal_mma_fallback.cpp core/metal/metal_resident_fallback.cpp core/metal/metal_flash_fallback.cpp core/metal/metal_gpu_graph_fallback.cpp core/metal/metal_smc_graph_fallback.cpp core/metal/metal_ternary_fallback.cpp
endif

LIB_TARGET := $(BUILD)/libexact_smc.$(LIB_EXT)

LIB_SRCS := \
  core/src/build_info.cpp \
  core/src/hw_caps.cpp \
  core/src/thread_pool.cpp \
  core/src/metrics_ring.cpp \
  core/src/decode_arena.cpp \
  core/smc/log_softmax.cpp \
  core/smc/smc_engine.cpp \
  core/smc/twisted_potential.cpp \
  core/smc/speculative_smc.cpp \
  core/smc/tree_speculative.cpp \
  core/smc/tree_adaptive_draft.cpp \
  core/smc/adaptive_smc.cpp \
  core/smc/formal_smc.cpp \
  core/kv/attention_kernel.cpp \
  core/kv/kv_pool.cpp \
  core/kv/radix_paged_kv.cpp \
  core/kv/quant_paged_kv.cpp \
  core/kv/continuous_scheduler.cpp \
  core/kv/flash_decode.cpp \
  core/kv/nvme_kv_swap.cpp \
  core/semantic/persistent_env.cpp \
  core/semantic/typed_automaton.cpp \
  core/semantic/ebnf_compiler.cpp \
  core/semantic/grammar_runtime.cpp \
  core/semantic/token_trie_mask.cpp \
  core/semantic/schema_interval_solver.cpp \
  core/gguf/gguf_parser.cpp \
  core/gguf/gguf_mmap.cpp \
  core/gguf/quant_gemv.cpp \
  core/gguf/quant_gemv_mt.cpp \
  core/gguf/quant_gemm_mt.cpp \
  core/gguf/kquant_gemv.cpp \
  core/gguf/extra_quant_gemv.cpp \
  core/gguf/iq_quant_gemv.cpp \
  core/gguf/ternary_lut_gemv.cpp \
  core/gguf/gguf_tokenizer.cpp \
  core/gguf/gguf_shards_rope.cpp \
  core/model/transformer_ops.cpp \
  core/model/gguf_transformer.cpp \
  core/model/batched_decode.cpp \
  core/model/multi_arch_loader.cpp \
  core/model/moe_router.cpp \
  core/model/chunked_prefill.cpp \
  core/memory/lyapunov_fast_state.cpp \
  core/pcec/sha256_merkle.cpp \
  core/pcec/merkle_proof.cpp \
  core/pcec/sha512.cpp \
  core/pcec/ed25519.cpp \
  core/pcec/ed25519_batch.cpp \
  core/pcec/replay_audit.cpp

SAN_SRCS := $(LIB_SRCS) core/metal/metal_fallback.cpp core/metal/metal_fused_fallback.cpp core/metal/metal_mma_fallback.cpp core/metal/metal_resident_fallback.cpp core/metal/metal_flash_fallback.cpp core/metal/metal_gpu_graph_fallback.cpp core/metal/metal_smc_graph_fallback.cpp core/metal/metal_ternary_fallback.cpp

TEST_SRCS := \
  core/tests/test_main.cpp \
  core/tests/test_abi.cpp \
  core/tests/test_smc_convergence.cpp \
  core/tests/test_kv_cache.cpp \
  core/tests/test_kv_quant.cpp \
  core/tests/test_scheduler.cpp \
  core/tests/test_semantic.cpp \
  core/tests/test_grammar.cpp \
  core/tests/test_trie_mask.cpp \
  core/tests/test_gguf.cpp \
  core/tests/test_transformer.cpp \
  core/tests/test_memory.cpp \
  core/tests/test_gemv_mt.cpp \
  core/tests/test_metal.cpp \
  core/tests/test_kquants_tok.cpp \
  core/tests/test_pcec.cpp \
  core/tests/test_ed25519.cpp \
  core/tests/test_flash_decode.cpp \
  core/tests/test_gemm_batch.cpp \
  core/tests/test_twisted_smc.cpp \
  core/tests/test_speculative_smc.cpp \
  core/tests/test_tree_spec.cpp \
  core/tests/test_batched_model.cpp \
  core/tests/test_multi_arch.cpp \
  core/tests/test_extra_quants_resident.cpp \
  core/tests/test_gpu_graph.cpp \
  core/tests/test_ternary.cpp \
  core/tests/test_chunked_prefill.cpp \
  core/tests/test_adaptive_smc.cpp \
  core/tests/test_kv_swap.cpp \
  core/tests/test_metrics.cpp \
  core/tests/test_iq_quants.cpp \
  core/tests/test_gguf_ext.cpp \
  core/tests/test_moe.cpp \
  core/tests/test_formal_smc.cpp \
  core/tests/test_constraints.cpp \
  core/tests/test_arena.cpp \
  core/tests/test_replay.cpp \
  core/tests/test_diff_fuzz.cpp

BENCH_SRCS := \
  core/bench/bench_runner.cpp \
  core/bench/roofline.cpp

.PHONY: all release san_mem san_thread clean

all: release

release: $(LIB_TARGET) $(BUILD)/test_suite $(BUILD)/test_zero_malloc $(BUILD)/test_c11_abi $(BUILD)/exact-smc $(if $(BENCH_SRCS),$(BUILD)/bench_runner)

$(BUILD):
	@mkdir -p $(BUILD)

ifneq ($(METAL_OBJ),)
$(BUILD)/metal_ctx.o: core/metal/metal_ctx.mm core/metal/metal_internal.hpp core/metal/metal_shaders.h core/metal/metal_shaders_basic.h core/metal/metal_shaders_basic_gemm.h core/metal/metal_shaders_kquant.h core/metal/metal_shaders_fused.h | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_gemv.o: core/metal/metal_gemv.mm core/metal/metal_internal.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_gemm.o: core/metal/metal_gemm.mm core/metal/metal_internal.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_fused.o: core/metal/metal_fused.mm core/metal/metal_internal.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_mma.o: core/metal/metal_mma.mm core/metal/metal_internal.hpp core/metal/metal_mma_shaders.h | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_resident_decode.o: core/metal/metal_resident_decode.mm core/metal/metal_internal.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_flash.o: core/metal/metal_flash.mm core/metal/metal_internal.hpp core/metal/metal_flash_psos.hpp core/metal/metal_shaders_flash.h core/metal/metal_flash_mma_shaders.h core/kv/kv_internal.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -Icore/kv -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_gpu_graph.o: core/metal/metal_gpu_graph.mm core/metal/metal_internal.hpp core/metal/metal_gpu_graph_psos.hpp core/metal/metal_gpu_graph_shaders.h | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_smc_graph.o: core/metal/metal_smc_graph.mm core/metal/metal_internal.hpp core/metal/metal_smc_graph_shaders.h core/metal/metal_smc_graph_cpu.hpp | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@

$(BUILD)/metal_ternary.o: core/metal/metal_ternary.mm core/metal/metal_internal.hpp core/metal/metal_ternary_shaders.h | $(BUILD)
	$(CXX) -x objective-c++ $(REL_FLAGS) -fPIC -fobjc-arc -DESMC_ENABLE_METAL=1 -c $< -o $@
endif

$(LIB_TARGET): $(LIB_SRCS) $(REL_METAL_SRC) $(METAL_OBJ) | $(BUILD)
	$(CXX) $(REL_FLAGS) -fPIC $(SHARED_FLAG) -o $@ $(LIB_SRCS) $(REL_METAL_SRC) $(METAL_LINK)

$(BUILD)/test_suite: $(TEST_SRCS) $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ $(TEST_SRCS) -L$(BUILD) -lexact_smc $(RPATH_FLAG)

$(BUILD)/test_zero_malloc: core/tests/test_zero_malloc.cpp $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ core/tests/test_zero_malloc.cpp -L$(BUILD) -lexact_smc $(RPATH_FLAG)

$(BUILD)/test_c11_abi: core/tests/test_c11_abi.c $(LIB_TARGET) | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -Icore/include -o $@ core/tests/test_c11_abi.c -L$(BUILD) -lexact_smc $(RPATH_FLAG)

$(BUILD)/exact-smc: core/cli/exact_smc_main.cpp $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ core/cli/exact_smc_main.cpp -L$(BUILD) -lexact_smc $(RPATH_FLAG)

ifneq ($(BENCH_SRCS),)
$(BUILD)/bench_runner: $(BENCH_SRCS) $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ $(BENCH_SRCS) -L$(BUILD) -lexact_smc $(RPATH_FLAG)
endif

san_mem: $(SAN_SRCS) $(TEST_SRCS) | $(BUILD)
	$(CXX) $(ASAN_FLAGS) -o $(BUILD)/test_suite_asan $(SAN_SRCS) $(TEST_SRCS)

san_thread: $(SAN_SRCS) $(TEST_SRCS) | $(BUILD)
	$(CXX) $(TSAN_FLAGS) -o $(BUILD)/test_suite_tsan $(SAN_SRCS) $(TEST_SRCS)

clean:
	rm -rf $(BUILD)
