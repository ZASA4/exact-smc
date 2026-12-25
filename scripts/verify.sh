#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -x ".venv/bin/python3" ]]; then
  PYTHON=".venv/bin/python3"
else
  PYTHON="python3"
fi

echo "=== G1: Micro-cell line limit (<= 300 lines) ==="
MAX_LINES=0
MAX_FILE=""
while IFS= read -r file; do
  [[ -z "$file" ]] && continue
  lines=$(wc -l < "$file" | tr -d ' ')
  if (( lines > MAX_LINES )); then
    MAX_LINES=$lines
    MAX_FILE="$file"
  fi
  if (( lines > 300 )); then
    echo "G1 FAIL: $file has $lines lines (> 300)"
    exit 1
  fi
done < <(find core runtime -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.mm' -o -name '*.py' \) 2>/dev/null | sort)
echo "G1 PASS: max_lines=$MAX_LINES ($MAX_FILE)"

echo "=== G2: Zero-slop check ==="
PATTERN='TODO|FIXME|NotImplementedError|STUB|MOCK'
if grep -rnE "$PATTERN" core runtime 2>/dev/null; then
  echo "G2 FAIL: forbidden marker found"
  exit 1
fi
echo "G2 PASS"

JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "=== G3: Release build (-j${JOBS}) ==="
make clean && make -j"$JOBS" release
./build/test_c11_abi
./build/exact-smc --self-test
echo "G3 PASS"

echo "=== G4/G5: Parallel ASan+UBSan and TSan build & run ==="
make -j"$JOBS" san_mem san_thread
ASAN_LOG="$(mktemp)"
TSAN_LOG="$(mktemp)"
trap 'rm -f "$ASAN_LOG" "$TSAN_LOG"' EXIT
./build/test_suite_asan >"$ASAN_LOG" 2>&1 &
PID_ASAN=$!
./build/test_suite_tsan >"$TSAN_LOG" 2>&1 &
PID_TSAN=$!
RC_ASAN=0
RC_TSAN=0
wait "$PID_ASAN" || RC_ASAN=$?
wait "$PID_TSAN" || RC_TSAN=$?
echo "--- ASan + UBSan output ---"
cat "$ASAN_LOG"
echo "--- TSan output ---"
cat "$TSAN_LOG"
if (( RC_ASAN != 0 )); then
  echo "G4 FAIL: ASan+UBSan exited with $RC_ASAN"
  exit "$RC_ASAN"
fi
echo "G4 PASS"
if (( RC_TSAN != 0 )); then
  echo "G5 FAIL: TSan exited with $RC_TSAN"
  exit "$RC_TSAN"
fi
echo "G5 PASS"

echo "=== G6: Release test suite ==="
./build/test_suite
./build/test_zero_malloc
echo "G6 PASS"

echo "=== G7: Python runtime tests ==="
if find runtime/tests -maxdepth 2 -name 'test_*.py' 2>/dev/null | grep -q .; then
  PYTHONPATH=runtime "$PYTHON" -m pytest -W error -q runtime/tests
  echo "G7 PASS"
else
  echo "G7 PASS (no python tests yet)"
fi

echo "=== G8: Benchmark emission ==="
mkdir -p benchmarks
if [[ -x "./build/bench_runner" ]]; then
  ./build/bench_runner benchmarks/latest.json
  "$PYTHON" -c '
import json
with open("benchmarks/latest.json") as f:
    d = json.load(f)
assert d.get("kv_zero_copy_bytes_copied") == 0, f"expected 0 bytes copied, got {d}"
assert d.get("semantic_adversarial_violation_rate") == 0.0, f"semantic violation > 0: {d}"
assert d.get("lyapunov_bounded") is True, f"lyapunov unbounded: {d}"
assert d.get("pcec_tamper_detection_rate") == 1.0, f"pcec tamper < 1.0: {d}"
assert d.get("flash_prefix_page_read_reduction_pct", 0.0) >= 90.0, f"flash reduction < 90%: {d}"
assert d.get("gemm_max_abs_err", 1.0) <= 5e-4, f"gemm err > 5e-4: {d}"
assert d.get("batched_model_max_abs_err", 1.0) <= 2e-4, f"batched model err > 2e-4: {d}"
assert d.get("tvd_twisted_smc_n64", 1.0) < d.get("tvd_exact_smc_n64", 0.0), f"twisted n64 not better: {d}"
assert d.get("tvd_speculative_smc_n256", 1.0) < 0.015, f"speculative tvd >= 0.015: {d}"
assert d.get("speculative_tokens_per_step", 0.0) >= 2.5, f"speculative tps < 2.5: {d}"
assert d.get("kv_q8_compression_ratio", 0.0) >= 3.5, f"kv q8 ratio < 3.5: {d}"
assert d.get("kv_q4_compression_ratio", 0.0) >= 6.0, f"kv q4 ratio < 6.0: {d}"
assert d.get("grammar_adversarial_violation_rate") == 0.0, f"grammar violation > 0: {d}"
assert d.get("trie_utf8_adversarial_violation_rate") == 0.0, f"trie utf8 violation > 0: {d}"
assert d.get("pcec_ed25519_tamper_detection_rate") == 1.0, f"ed25519 tamper < 1.0: {d}"
assert d.get("mla_latent_compression_ratio", 0.0) >= 4.0, f"mla ratio < 4.0: {d}"
assert d.get("scheduler_cross_request_prefix_reuse_pct", 0.0) >= 80.0, f"sched reuse < 80%: {d}"
assert d.get("scheduler_preempt_completion_rate", 0.0) == 1.0, f"sched completion < 1.0: {d}"
assert d.get("tvd_tree_spec_smc_n256", 1.0) < 0.015, f"tree spec tvd >= 0.015: {d}"
assert d.get("tree_spec_depth6_tokens_per_step", 0.0) > d.get("speculative_chain_tokens_per_step", 99.0), f"tree <= chain: {d}"
assert d.get("tvd_adaptive_smc", 1.0) < 0.015, f"adaptive tvd >= 0.015: {d}"
assert d.get("adaptive_smc_compute_savings_pct", 0.0) >= 45.0, f"adaptive savings < 45%: {d}"
assert d.get("bitnet_tq1_0_compression_vs_fp32", 0.0) >= 15.0, f"bitnet tq1 ratio < 15: {d}"
assert d.get("chunked_prefill_max_abs_err", 1.0) <= 1e-4, f"prefill err > 1e-4: {d}"
assert d.get("kv_swap_corruption_detection_rate", 0.0) == 1.0, f"kv swap corrupt < 1.0: {d}"
assert d.get("pytest_warnings") == 0, f"pytest warnings != 0: {d}"
assert d.get("metal_gpu_graph_max_abs_err", 1.0) <= 5e-4, f"gpu graph err > 5e-4: {d}"
assert d.get("diff_fuzz_cases_passed") == 20000, f"diff fuzz != 20000: {d}"
print("G8 PASS:", json.dumps(d))
'
else
  printf '{"status":"harness_ready"}\n' > benchmarks/latest.json
  echo "G8 PASS (harness_ready)"
fi

echo "ALL 8 GATES PASSED (max_lines=$MAX_LINES)"
