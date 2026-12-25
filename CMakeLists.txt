cmake_minimum_required(VERSION 3.20)
project(exact_smc VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

set(ESMC_BASE_FLAGS -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wnull-dereference)
set(ESMC_REL_FLAGS ${ESMC_BASE_FLAGS} -O3)

set(ESMC_LIB_SRCS
  core/src/build_info.cpp
  core/src/hw_caps.cpp
  core/src/thread_pool.cpp
  core/src/metrics_ring.cpp
  core/src/decode_arena.cpp
  core/smc/log_softmax.cpp
  core/smc/smc_engine.cpp
  core/smc/twisted_potential.cpp
  core/smc/speculative_smc.cpp
  core/smc/tree_speculative.cpp
  core/smc/tree_adaptive_draft.cpp
  core/smc/adaptive_smc.cpp
  core/smc/formal_smc.cpp
  core/kv/attention_kernel.cpp
  core/kv/kv_pool.cpp
  core/kv/radix_paged_kv.cpp
  core/kv/quant_paged_kv.cpp
  core/kv/continuous_scheduler.cpp
  core/kv/flash_decode.cpp
  core/kv/nvme_kv_swap.cpp
  core/semantic/persistent_env.cpp
  core/semantic/typed_automaton.cpp
  core/semantic/ebnf_compiler.cpp
  core/semantic/grammar_runtime.cpp
  core/semantic/token_trie_mask.cpp
  core/semantic/schema_interval_solver.cpp
  core/gguf/gguf_parser.cpp
  core/gguf/gguf_mmap.cpp
  core/gguf/quant_gemv.cpp
  core/gguf/quant_gemv_mt.cpp
  core/gguf/quant_gemm_mt.cpp
  core/gguf/kquant_gemv.cpp
  core/gguf/extra_quant_gemv.cpp
  core/gguf/iq_quant_gemv.cpp
  core/gguf/ternary_lut_gemv.cpp
  core/gguf/gguf_tokenizer.cpp
  core/gguf/gguf_shards_rope.cpp
  core/model/transformer_ops.cpp
  core/model/gguf_transformer.cpp
  core/model/batched_decode.cpp
  core/model/multi_arch_loader.cpp
  core/model/moe_router.cpp
  core/model/chunked_prefill.cpp
  core/memory/lyapunov_fast_state.cpp
  core/pcec/sha256_merkle.cpp
  core/pcec/merkle_proof.cpp
  core/pcec/sha512.cpp
  core/pcec/ed25519.cpp
  core/pcec/ed25519_batch.cpp
  core/pcec/replay_audit.cpp
)

set(ESMC_METAL_SRCS "")
set(ESMC_METAL_LIBS "")
if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(ESMC_METAL_SRCS
    core/metal/metal_ctx.mm
    core/metal/metal_gemv.mm
    core/metal/metal_gemm.mm
    core/metal/metal_fused.mm
    core/metal/metal_mma.mm
    core/metal/metal_resident_decode.mm
    core/metal/metal_flash.mm
    core/metal/metal_gpu_graph.mm
    core/metal/metal_smc_graph.mm
    core/metal/metal_ternary.mm
  )
  set_source_files_properties(${ESMC_METAL_SRCS} PROPERTIES
    COMPILE_OPTIONS "-fobjc-arc;-DESMC_ENABLE_METAL=1;-Wall;-Wextra;-Werror;-Wshadow;-Wformat=2;-Wnull-dereference;-O3"
  )
  set_source_files_properties(core/metal/metal_flash.mm PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/core/kv"
  )
  find_library(METAL_FRAMEWORK Metal REQUIRED)
  find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
  set(ESMC_METAL_LIBS ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
else()
  list(APPEND ESMC_LIB_SRCS
    core/metal/metal_fallback.cpp
    core/metal/metal_fused_fallback.cpp
    core/metal/metal_mma_fallback.cpp
    core/metal/metal_resident_fallback.cpp
    core/metal/metal_flash_fallback.cpp
    core/metal/metal_gpu_graph_fallback.cpp
    core/metal/metal_smc_graph_fallback.cpp
    core/metal/metal_ternary_fallback.cpp
  )
endif()

add_library(exact_smc SHARED ${ESMC_LIB_SRCS} ${ESMC_METAL_SRCS})
target_include_directories(exact_smc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_compile_options(exact_smc PRIVATE ${ESMC_REL_FLAGS})
target_link_libraries(exact_smc PRIVATE Threads::Threads ${ESMC_METAL_LIBS})

add_executable(exact-smc core/cli/exact_smc_main.cpp)
target_compile_options(exact-smc PRIVATE ${ESMC_REL_FLAGS})
target_link_libraries(exact-smc PRIVATE exact_smc Threads::Threads)

add_executable(test_c11_abi core/tests/test_c11_abi.c)
target_compile_options(test_c11_abi PRIVATE ${ESMC_BASE_FLAGS} -O2)
target_link_libraries(test_c11_abi PRIVATE exact_smc)

add_executable(test_zero_malloc core/tests/test_zero_malloc.cpp)
target_compile_options(test_zero_malloc PRIVATE ${ESMC_REL_FLAGS})
target_link_libraries(test_zero_malloc PRIVATE exact_smc Threads::Threads)

set(ESMC_TEST_SRCS
  core/tests/test_main.cpp
  core/tests/test_abi.cpp
  core/tests/test_smc_convergence.cpp
  core/tests/test_kv_cache.cpp
  core/tests/test_kv_quant.cpp
  core/tests/test_scheduler.cpp
  core/tests/test_semantic.cpp
  core/tests/test_grammar.cpp
  core/tests/test_trie_mask.cpp
  core/tests/test_gguf.cpp
  core/tests/test_transformer.cpp
  core/tests/test_memory.cpp
  core/tests/test_gemv_mt.cpp
  core/tests/test_metal.cpp
  core/tests/test_kquants_tok.cpp
  core/tests/test_pcec.cpp
  core/tests/test_ed25519.cpp
  core/tests/test_flash_decode.cpp
  core/tests/test_gemm_batch.cpp
  core/tests/test_twisted_smc.cpp
  core/tests/test_speculative_smc.cpp
  core/tests/test_tree_spec.cpp
  core/tests/test_batched_model.cpp
  core/tests/test_multi_arch.cpp
  core/tests/test_extra_quants_resident.cpp
  core/tests/test_gpu_graph.cpp
  core/tests/test_ternary.cpp
  core/tests/test_chunked_prefill.cpp
  core/tests/test_adaptive_smc.cpp
  core/tests/test_kv_swap.cpp
  core/tests/test_metrics.cpp
  core/tests/test_iq_quants.cpp
  core/tests/test_gguf_ext.cpp
  core/tests/test_moe.cpp
  core/tests/test_formal_smc.cpp
  core/tests/test_constraints.cpp
  core/tests/test_arena.cpp
  core/tests/test_replay.cpp
  core/tests/test_diff_fuzz.cpp
)

add_executable(test_suite ${ESMC_TEST_SRCS})
target_compile_options(test_suite PRIVATE ${ESMC_REL_FLAGS})
target_link_libraries(test_suite PRIVATE exact_smc Threads::Threads)

enable_testing()
add_test(NAME c11_abi COMMAND test_c11_abi)
add_test(NAME zero_malloc COMMAND test_zero_malloc)
add_test(NAME native_self_test COMMAND exact-smc --self-test)
add_test(NAME cpp_test_suite COMMAND test_suite)
