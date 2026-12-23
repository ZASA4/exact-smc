UNAME_S := $(shell uname -s)

CXX      ?= c++
BUILD    := build
INCLUDES := -Icore/include

BASE_FLAGS := -std=c++20 -Wall -Wextra -Werror -pthread $(INCLUDES)
REL_FLAGS  := $(BASE_FLAGS) -O3
ASAN_FLAGS := $(BASE_FLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
TSAN_FLAGS := $(BASE_FLAGS) -O1 -g -fsanitize=thread

ifeq ($(UNAME_S),Darwin)
  LIB_EXT     := dylib
  SHARED_FLAG := -dynamiclib -install_name @rpath/libexact_smc.dylib
  RPATH_FLAG  := -Wl,-rpath,@executable_path
else
  LIB_EXT     := so
  SHARED_FLAG := -shared
  RPATH_FLAG  := -Wl,-rpath,'$$ORIGIN'
endif

LIB_TARGET := $(BUILD)/libexact_smc.$(LIB_EXT)

LIB_SRCS := \
  core/src/build_info.cpp \
  core/src/hw_caps.cpp \
  core/src/thread_pool.cpp \
  core/smc/log_softmax.cpp \
  core/smc/smc_engine.cpp \
  core/kv/attention_kernel.cpp \
  core/kv/kv_pool.cpp \
  core/kv/radix_paged_kv.cpp \
  core/semantic/persistent_env.cpp \
  core/semantic/typed_automaton.cpp \
  core/gguf/gguf_parser.cpp \
  core/gguf/gguf_mmap.cpp \
  core/gguf/quant_gemv.cpp \
  core/gguf/quant_gemv_mt.cpp \
  core/model/transformer_ops.cpp \
  core/model/gguf_transformer.cpp \
  core/memory/lyapunov_fast_state.cpp

TEST_SRCS := \
  core/tests/test_main.cpp \
  core/tests/test_abi.cpp \
  core/tests/test_smc_convergence.cpp \
  core/tests/test_kv_cache.cpp \
  core/tests/test_semantic.cpp \
  core/tests/test_gguf.cpp \
  core/tests/test_transformer.cpp \
  core/tests/test_memory.cpp \
  core/tests/test_gemv_mt.cpp

BENCH_SRCS := \
  core/bench/bench_runner.cpp

.PHONY: all release san_mem san_thread clean

all: release

release: $(LIB_TARGET) $(BUILD)/test_suite $(if $(BENCH_SRCS),$(BUILD)/bench_runner)

$(BUILD):
	@mkdir -p $(BUILD)

$(LIB_TARGET): $(LIB_SRCS) | $(BUILD)
	$(CXX) $(REL_FLAGS) -fPIC $(SHARED_FLAG) -o $@ $(LIB_SRCS)

$(BUILD)/test_suite: $(TEST_SRCS) $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ $(TEST_SRCS) -L$(BUILD) -lexact_smc $(RPATH_FLAG)

ifneq ($(BENCH_SRCS),)
$(BUILD)/bench_runner: $(BENCH_SRCS) $(LIB_TARGET) | $(BUILD)
	$(CXX) $(REL_FLAGS) -o $@ $(BENCH_SRCS) -L$(BUILD) -lexact_smc $(RPATH_FLAG)
endif

san_mem: $(LIB_SRCS) $(TEST_SRCS) | $(BUILD)
	$(CXX) $(ASAN_FLAGS) -o $(BUILD)/test_suite_asan $(LIB_SRCS) $(TEST_SRCS)

san_thread: $(LIB_SRCS) $(TEST_SRCS) | $(BUILD)
	$(CXX) $(TSAN_FLAGS) -o $(BUILD)/test_suite_tsan $(LIB_SRCS) $(TEST_SRCS)

clean:
	rm -rf $(BUILD)
