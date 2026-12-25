#include "exact_smc_gguf_ext.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
template <typename T> void push_le(std::vector<uint8_t>& b, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}
void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_le<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
std::string write_shard(uint32_t split_no, const char* tensor_name, float val, const char* tmpl) {
    std::vector<uint8_t> b;
    push_le<uint32_t>(b, ESMC_GGUF_MAGIC);
    push_le<uint32_t>(b, ESMC_GGUF_VERSION_3);
    push_le<uint64_t>(b, 1);
    push_le<uint64_t>(b, tmpl ? 5 : 2);
    push_str(b, "split.no"); push_le<uint32_t>(b, 4); push_le<uint32_t>(b, split_no);
    push_str(b, "split.count"); push_le<uint32_t>(b, 4); push_le<uint32_t>(b, 2);
    if (tmpl) {
        push_str(b, "tokenizer.chat_template"); push_le<uint32_t>(b, 8); push_str(b, tmpl);
        push_str(b, "rope.scaling.type"); push_le<uint32_t>(b, 8); push_str(b, "yarn");
        push_str(b, "rope.scaling.factor"); push_le<uint32_t>(b, 6); push_le<float>(b, 4.0f);
    }
    push_str(b, tensor_name);
    push_le<uint32_t>(b, 1); push_le<uint64_t>(b, 4);
    push_le<uint32_t>(b, ESMC_GGML_F32); push_le<uint64_t>(b, 0);
    while ((b.size() % 32u) != 0) b.push_back(0);
    for (int i = 0; i < 4; ++i) push_le<float>(b, val + float(i));
    char path[] = "/tmp/esmc_shard_XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) return "";
    ::close(fd);
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    return path;
}
}

int test_gguf_ext() {
    const std::string p1 = write_shard(0, "blk.0.attn_q.weight", 1.0f, "<|im_start|>{{msg}}<|im_end|>");
    const std::string p2 = write_shard(1, "blk.1.attn_k.weight", 5.0f, nullptr);
    if (p1.empty() || p2.empty()) return 1;
    const char* paths[2] = {p1.c_str(), p2.c_str()};
    esmc_gguf_sharded_t* sh = nullptr;
    if (esmc_gguf_sharded_open(paths, 2, 0, &sh) != ESMC_OK) { ::unlink(p1.c_str()); ::unlink(p2.c_str()); return 2; }
    esmc_gguf_tensor_info_t info{};
    size_t sidx = 99;
    bool ok = esmc_gguf_sharded_total_tensors(sh) == 2 &&
              esmc_gguf_sharded_find_tensor(sh, "blk.0.attn_q.weight", &info, &sidx) == ESMC_OK && sidx == 0 &&
              std::fabs(static_cast<const float*>(info.data)[2] - 3.0f) < 1e-6f &&
              esmc_gguf_sharded_find_tensor(sh, "blk.1.attn_k.weight", &info, &sidx) == ESMC_OK && sidx == 1 &&
              std::fabs(static_cast<const float*>(info.data)[3] - 8.0f) < 1e-6f;
    esmc_gguf_sharded_close(sh);
    if (!ok) { ::unlink(p1.c_str()); ::unlink(p2.c_str()); return 3; }

    // Chat template & YaRN RoPE metadata from shard 0.
    esmc_gguf_t* g0 = nullptr;
    if (esmc_gguf_open_mmap(p1.c_str(), 0, &g0) != ESMC_OK) return 4;
    char tmpl[64]{};
    esmc_rope_config_t rcfg{};
    ok = esmc_gguf_extract_chat_template(g0, tmpl, sizeof(tmpl)) == ESMC_OK &&
         std::strstr(tmpl, "<|im_start|>") != nullptr &&
         esmc_rope_config_from_gguf(g0, &rcfg) == ESMC_OK &&
         rcfg.type == ESMC_ROPE_YARN &&
         std::fabs(rcfg.attention_factor - (0.1f * std::log(4.0f) + 1.0f)) < 1e-6f;
    esmc_gguf_close(g0);
    ::unlink(p1.c_str()); ::unlink(p2.c_str());
    if (!ok) return 5;

    // Llama-3 smooth RoPE analytical check.
    esmc_rope_config_t l3{ESMC_ROPE_LLAMA3, 500000.0f, 32.0f, 1.0f, 4.0f, 8192u, 1.0f};
    float freqs[32]{};
    esmc_rope_compute_inv_freq(&l3, 64u, freqs);
    const float ref0 = 1.0f;
    const float ref_last = (1.0f / std::pow(500000.0f, 62.0f / 64.0f)) / 32.0f;
    if (std::fabs(freqs[0] - ref0) > 1e-6f || std::fabs(freqs[31] - ref_last) > 1e-6f) return 6;

    // GPT-2 byte-BPE round-trip with Arabic UTF-8 + special tokens.
    const char* ar = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 hello!";
    char ubuf[128]{}; size_t ulen = 0;
    uint8_t bbuf[128]{}; size_t blen = 0;
    if (esmc_gpt2_bytes_to_unicode(reinterpret_cast<const uint8_t*>(ar), std::strlen(ar), ubuf, sizeof(ubuf), &ulen) != ESMC_OK) return 7;
    if (esmc_gpt2_unicode_to_bytes(ubuf, ulen, bbuf, sizeof(bbuf), &blen) != ESMC_OK) return 8;
    if (blen != std::strlen(ar) || std::memcmp(bbuf, ar, blen) != 0) return 9;

    const char* specials[2] = {"<|im_start|>", "<|eot_id|>"};
    const char* chat = "<|im_start|>hi<|eot_id|>ok";
    esmc_text_span_t spans[8]{}; size_t ns = 0;
    if (esmc_gpt2_split_special_tokens(chat, std::strlen(chat), specials, 2, spans, 8, &ns) != ESMC_OK) return 10;
    if (ns != 4 || !spans[0].is_special || spans[1].is_special || !spans[2].is_special || spans[3].is_special) return 11;

    std::printf("  GgufExt(2-shard, YaRN/Llama3-RoPE, GPT2-byteBPE+specials): PASS\n");
    return 0;
}
