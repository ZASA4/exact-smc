#include "exact_smc.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool decode_hex(const std::string& h, uint8_t* out, size_t n) {
    if (h.size() != n * 2u) return false;
    for (size_t i = 0; i < n; ++i) {
        const int hi = hex_val(h[2u * i]), lo = hex_val(h[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

std::string json_get_str(const std::string& doc, const char* key) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t kpos = doc.find(pat);
    if (kpos == std::string::npos) return "";
    const size_t colon = doc.find(':', kpos + pat.size());
    if (colon == std::string::npos) return "";
    const size_t q1 = doc.find('"', colon + 1u);
    if (q1 == std::string::npos) return "";
    const size_t q2 = doc.find('"', q1 + 1u);
    if (q2 == std::string::npos) return "";
    return doc.substr(q1 + 1u, q2 - q1 - 1u);
}

bool json_get_u64(const std::string& doc, const char* key, uint64_t* out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t kpos = doc.find(pat);
    if (kpos == std::string::npos) return false;
    const size_t colon = doc.find(':', kpos + pat.size());
    if (colon == std::string::npos) return false;
    size_t p = colon + 1u;
    while (p < doc.size() && (doc[p] == ' ' || doc[p] == '\t' || doc[p] == '\n')) ++p;
    if (p >= doc.size() || doc[p] < '0' || doc[p] > '9') return false;
    *out = std::strtoull(doc.c_str() + p, nullptr, 10);
    return true;
}

bool json_get_u32_vec(const std::string& doc, const char* key, std::vector<uint32_t>& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t kpos = doc.find(pat);
    if (kpos == std::string::npos) return false;
    const size_t lb = doc.find('[', kpos + pat.size());
    const size_t rb = doc.find(']', lb == std::string::npos ? 0 : lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    out.clear();
    size_t p = lb + 1u;
    while (p < rb) {
        while (p < rb && (doc[p] == ' ' || doc[p] == ',' || doc[p] == '\n' || doc[p] == '\t')) ++p;
        if (p >= rb) break;
        out.push_back(uint32_t(std::strtoul(doc.c_str() + p, nullptr, 10)));
        while (p < rb && doc[p] >= '0' && doc[p] <= '9') ++p;
    }
    return true;
}

std::string slurp(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool load_pcec_from_json(const std::string& doc, esmc_pcec_t* cert) {
    static const char* kFields[6] = {
        "gguf_header_sha256", "semantic_policy_sha256", "smc_config_hash",
        "ess_resampling_trace_hash", "output_token_ids_hash", "lyapunov_state_hash"
    };
    uint8_t* dst[6] = {
        cert->gguf_header_sha256, cert->semantic_policy_sha256, cert->smc_config_hash,
        cert->ess_resampling_trace_hash, cert->output_token_ids_hash, cert->lyapunov_state_hash
    };
    for (int i = 0; i < 6; ++i) {
        if (!decode_hex(json_get_str(doc, kFields[i]), dst[i], 32u)) return false;
    }
    return decode_hex(json_get_str(doc, "merkle_root"), cert->merkle_root, 32u) &&
           decode_hex(json_get_str(doc, "auth_tag"), cert->auth_tag, 32u);
}

int cmd_self_test() {
    esmc_hw_caps_t caps{};
    if (esmc_query_hw_caps(&caps) != ESMC_OK) return 1;
    uint8_t seed[32]; std::memset(seed, 0x5A, 32);
    uint8_t pk[32], sk[64], gg[32], pol[32];
    std::memset(gg, 0x11, 32); std::memset(pol, 0x22, 32);
    if (esmc_ed25519_keypair(seed, pk, sk) != ESMC_OK) return 2;
    const uint32_t prompt[4] = {1, 2, 3, 4};
    uint32_t out_t[8]{};
    esmc_pcec_t cert{};
    esmc_replay_envelope_t env{};
    if (esmc_replay_record(12345ULL, 256u, 16u, gg, pol, prompt, 4u, 8u, sk, out_t, &cert, &env) != ESMC_OK) return 3;
    if (esmc_replay_verify_forensic(&env, &cert, prompt, out_t) != ESMC_REPLAY_OK) return 4;
    esmc_ed25519_zeroize(sk, sizeof(sk));
    std::printf("[PASS] exact-smc native self-test (arch=%s, replay=OK, ed25519=OK)\n", caps.arch_name);
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: exact-smc --version|--hw-caps|--inspect-gguf <p>|--verify-pcec <p>|--replay <p>|--self-test\n");
        return 2;
    }
    const std::string arg = argv[1];
    if (arg == "--version") {
        std::printf("exact-smc v1.0.0\n");
        return 0;
    }
    if (arg == "--hw-caps") {
        esmc_hw_caps_t c{};
        if (esmc_query_hw_caps(&c) != ESMC_OK) return 1;
        char mname[128]{};
        esmc_metal_device_name(mname, sizeof(mname));
        std::printf("{\"arch\":\"%s\",\"neon\":%s,\"metal\":%s,\"metal_device\":\"%s\",\"cores\":%u,\"mem_gb\":%.2f}\n",
                    c.arch_name, c.has_neon ? "true" : "false",
                    esmc_metal_available() ? "true" : "false", mname,
                    c.logical_cores, double(c.unified_mem_bytes) / (1024.0 * 1024.0 * 1024.0));
        return 0;
    }
    if (arg == "--self-test") return cmd_self_test();
    if (arg == "--inspect-gguf" && argc >= 3) {
        esmc_gguf_t* g = nullptr;
        if (esmc_gguf_open_mmap(argv[2], 0, &g) != ESMC_OK) {
            std::fprintf(stderr, "ERROR: failed to open GGUF %s\n", argv[2]);
            return 1;
        }
        std::printf("{\"version\":%u,\"tensors\":%llu,\"kv_count\":%llu}\n",
                    esmc_gguf_version(g),
                    static_cast<unsigned long long>(esmc_gguf_tensor_count(g)),
                    static_cast<unsigned long long>(esmc_gguf_kv_count(g)));
        esmc_gguf_close(g);
        return 0;
    }
    if (arg == "--verify-pcec" && argc >= 3) {
        const std::string doc = slurp(argv[2]);
        esmc_pcec_t cert{};
        if (doc.empty() || !load_pcec_from_json(doc, &cert)) {
            std::fprintf(stderr, "ERROR: invalid PCEC json\n"); return 1;
        }
        const std::string pk_h = json_get_str(doc, "ed25519_public_key");
        const std::string sig_h = json_get_str(doc, "ed25519_signature");
        int valid = 0;
        if (!pk_h.empty() && !sig_h.empty()) {
            uint8_t pk[32], sig[64];
            if (decode_hex(pk_h, pk, 32u) && decode_hex(sig_h, sig, 64u)) {
                valid = esmc_pcec_verify_ed25519(&cert, pk, sig);
            }
        } else {
            static const uint8_t kDefKey[] = "exact-smc-pcec-default-v1";
            valid = esmc_pcec_verify(&cert, kDefKey, sizeof(kDefKey) - 1u);
        }
        std::printf("{\"valid\":%s}\n", valid ? "true" : "false");
        return valid ? 0 : 1;
    }
    if (arg == "--replay" && argc >= 3) {
        const std::string doc = slurp(argv[2]);
        esmc_pcec_t cert{};
        esmc_replay_envelope_t env{};
        uint64_t seed = 0, vs = 0, np = 0, mn = 0;
        std::vector<uint32_t> prompt, out_t;
        if (doc.empty() || !load_pcec_from_json(doc, &cert) ||
            !json_get_u64(doc, "seed", &seed) || !json_get_u64(doc, "vocab_size", &vs) ||
            !json_get_u64(doc, "n_particles", &np) || !json_get_u64(doc, "max_new_tokens", &mn) ||
            !json_get_u32_vec(doc, "prompt_tokens", prompt) ||
            !json_get_u32_vec(doc, "output_tokens", out_t) ||
            !decode_hex(json_get_str(doc, "policy_sha256"), env.policy_sha256, 32u) ||
            !decode_hex(json_get_str(doc, "merkle_root"), env.merkle_root, 32u) ||
            !decode_hex(json_get_str(doc, "ed25519_pub"), env.ed25519_pub, 32u) ||
            !decode_hex(json_get_str(doc, "ed25519_sig"), env.ed25519_sig, 64u)) {
            std::fprintf(stderr, "ERROR: invalid replay envelope\n"); return 1;
        }
        env.seed = seed; env.vocab_size = uint32_t(vs); env.n_particles = uint32_t(np);
        env.max_new_tokens = uint32_t(mn); env.prompt_len = uint32_t(prompt.size());
        env.output_len = uint32_t(out_t.size());
        const auto rc = esmc_replay_verify_forensic(&env, &cert, prompt.data(), out_t.data());
        std::printf("{\"replay_ok\":%s,\"status\":%d}\n", rc == ESMC_REPLAY_OK ? "true" : "false", int(rc));
        return rc == ESMC_REPLAY_OK ? 0 : 1;
    }
    std::fprintf(stderr, "ERROR: unknown command '%s'\n", arg.c_str());
    return 2;
}
