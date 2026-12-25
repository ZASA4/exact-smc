#include "gguf_internal.hpp"

namespace {

size_t scalar_byte_size(GgufValType t) {
    switch (t) {
        case GgufValType::U8:
        case GgufValType::I8:
        case GgufValType::Bool: return 1;
        case GgufValType::U16:
        case GgufValType::I16: return 2;
        case GgufValType::U32:
        case GgufValType::I32:
        case GgufValType::F32: return 4;
        case GgufValType::U64:
        case GgufValType::I64:
        case GgufValType::F64: return 8;
        default: return 0;
    }
}

bool skip_value(GgufCursor& cur, GgufValType t, int depth) {
    if (depth > 8) return false;
    if (t == GgufValType::String) {
        std::string tmp;
        return cur.read_string(&tmp);
    }
    if (t == GgufValType::Array) {
        uint32_t elem_t_raw = 0;
        uint64_t count = 0;
        if (!cur.read_le(&elem_t_raw) || !cur.read_le(&count) || count > kGgufMaxArrayElems) {
            return false;
        }
        const auto elem_t = static_cast<GgufValType>(elem_t_raw);
        const size_t elem_sz = scalar_byte_size(elem_t);
        if (elem_sz > 0) {
            if (count > (cur.size - cur.pos) / elem_sz) return false;
            return cur.skip(static_cast<size_t>(count) * elem_sz);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_value(cur, elem_t, depth + 1)) return false;
        }
        return true;
    }
    const size_t sz = scalar_byte_size(t);
    return sz > 0 && cur.skip(sz);
}

bool tensor_byte_size(esmc_ggml_type_t type, uint64_t elems, uint64_t* out_bytes) {
    switch (type) {
        case ESMC_GGML_F32:
            if (elems > std::numeric_limits<uint64_t>::max() / 4u) return false;
            *out_bytes = elems * 4u;
            return true;
        case ESMC_GGML_F16:
            if (elems > std::numeric_limits<uint64_t>::max() / 2u) return false;
            *out_bytes = elems * 2u;
            return true;
        case ESMC_GGML_Q4_0:
            if (elems % 32u != 0 || (elems / 32u) > std::numeric_limits<uint64_t>::max() / 18u) {
                return false;
            }
            *out_bytes = (elems / 32u) * 18u;
            return true;
        case ESMC_GGML_Q5_0:
            if (elems % 32u != 0 || (elems / 32u) > std::numeric_limits<uint64_t>::max() / 22u) {
                return false;
            }
            *out_bytes = (elems / 32u) * 22u;
            return true;
        case ESMC_GGML_Q8_0:
            if (elems % 32u != 0 || (elems / 32u) > std::numeric_limits<uint64_t>::max() / 34u) {
                return false;
            }
            *out_bytes = (elems / 32u) * 34u;
            return true;
        case ESMC_GGML_Q2_K:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 84u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 84u;
            return true;
        case ESMC_GGML_Q3_K:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 110u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 110u;
            return true;
        case ESMC_GGML_Q4_K:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 144u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 144u;
            return true;
        case ESMC_GGML_Q5_K:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 176u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 176u;
            return true;
        case ESMC_GGML_Q6_K:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 210u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 210u;
            return true;
        case ESMC_GGML_IQ4_XS:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 136u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 136u;
            return true;
        case ESMC_GGML_TQ1_0:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 54u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 54u;
            return true;
        case ESMC_GGML_TQ2_0:
            if (elems % 256u != 0 || (elems / 256u) > std::numeric_limits<uint64_t>::max() / 66u) {
                return false;
            }
            *out_bytes = (elems / 256u) * 66u;
            return true;
    }
    return false;
}

uint64_t align_up(uint64_t value, uint64_t align) {
    const uint64_t rem = value % align;
    return rem == 0 ? value : value + (align - rem);
}

}

esmc_status_t esmc_gguf_parse_internal(esmc_gguf_t* g) {
    GgufCursor cur{g->base, g->mapped_size, 0};
    uint32_t magic = 0;
    uint64_t n_tensors = 0;
    if (!cur.read_le(&magic) || magic != ESMC_GGUF_MAGIC) return ESMC_ERR_INVALID_ARG;
    if (!cur.read_le(&g->version) || g->version != ESMC_GGUF_VERSION_3) return ESMC_ERR_INVALID_ARG;
    if (!cur.read_le(&n_tensors) || !cur.read_le(&g->kv_count)) return ESMC_ERR_INVALID_ARG;
    if (n_tensors > kGgufMaxEntries || g->kv_count > kGgufMaxEntries) return ESMC_ERR_CAPACITY;

    for (uint64_t i = 0; i < g->kv_count; ++i) {
        std::string key;
        uint32_t vtype_raw = 0;
        if (!cur.read_string(&key) || !cur.read_le(&vtype_raw)) return ESMC_ERR_INVALID_ARG;
        const auto vtype = static_cast<GgufValType>(vtype_raw);
        if (vtype == GgufValType::U32) {
            uint32_t val = 0;
            if (!cur.read_le(&val)) return ESMC_ERR_INVALID_ARG;
            g->kv_u32[key] = val;
            if (key == "general.alignment" && val > 0 && (val & (val - 1u)) == 0) {
                g->alignment = val;
            }
        } else if (vtype == GgufValType::F32) {
            float val = 0.0f;
            if (!cur.read_le(&val)) return ESMC_ERR_INVALID_ARG;
            g->kv_f32[key] = val;
        } else if (vtype == GgufValType::String) {
            std::string val;
            if (!cur.read_string(&val)) return ESMC_ERR_INVALID_ARG;
            g->kv_str[key] = std::move(val);
        } else if (vtype == GgufValType::Array &&
                   (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                    key == "tokenizer.ggml.scores")) {
            uint32_t elem_t_raw = 0;
            uint64_t count = 0;
            if (!cur.read_le(&elem_t_raw) || !cur.read_le(&count) || count > kGgufMaxArrayElems) {
                return ESMC_ERR_INVALID_ARG;
            }
            const auto elem_t = static_cast<GgufValType>(elem_t_raw);
            if ((key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") &&
                elem_t == GgufValType::String) {
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    std::string s;
                    if (!cur.read_string(&s)) return ESMC_ERR_INVALID_ARG;
                    arr.push_back(std::move(s));
                }
                g->kv_str_arr[key] = std::move(arr);
            } else if (key == "tokenizer.ggml.scores" && elem_t == GgufValType::F32) {
                if (count > (cur.size - cur.pos) / 4u) return ESMC_ERR_INVALID_ARG;
                std::vector<float> arr(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    if (!cur.read_le(&arr[static_cast<size_t>(j)])) return ESMC_ERR_INVALID_ARG;
                }
                g->kv_f32_arr[key] = std::move(arr);
            } else {
                const size_t elem_sz = scalar_byte_size(elem_t);
                if (elem_sz > 0) {
                    if (count > (cur.size - cur.pos) / elem_sz) return ESMC_ERR_INVALID_ARG;
                    if (!cur.skip(static_cast<size_t>(count) * elem_sz)) return ESMC_ERR_INVALID_ARG;
                } else {
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!skip_value(cur, elem_t, 1)) return ESMC_ERR_INVALID_ARG;
                    }
                }
            }
        } else if (!skip_value(cur, vtype, 0)) {
            return ESMC_ERR_INVALID_ARG;
        }
    }

    g->tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        esmc_gguf_tensor_info_t info;
        std::memset(&info, 0, sizeof(info));
        uint32_t type_raw = 0;
        if (!cur.read_string(&name) || !cur.read_le(&info.n_dims) || info.n_dims == 0 || info.n_dims > 4) {
            return ESMC_ERR_INVALID_ARG;
        }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < info.n_dims; ++d) {
            if (!cur.read_le(&info.dims[d]) || info.dims[d] == 0) return ESMC_ERR_INVALID_ARG;
            if (elems > std::numeric_limits<uint64_t>::max() / info.dims[d]) return ESMC_ERR_NUMERICAL;
            elems *= info.dims[d];
        }
        if (!cur.read_le(&type_raw) || !cur.read_le(&info.offset)) return ESMC_ERR_INVALID_ARG;
        if (type_raw != ESMC_GGML_F32 && type_raw != ESMC_GGML_F16 &&
            type_raw != ESMC_GGML_Q4_0 && type_raw != ESMC_GGML_Q5_0 &&
            type_raw != ESMC_GGML_Q8_0 && type_raw != ESMC_GGML_Q2_K &&
            type_raw != ESMC_GGML_Q3_K && type_raw != ESMC_GGML_Q4_K &&
            type_raw != ESMC_GGML_Q5_K && type_raw != ESMC_GGML_Q6_K &&
            type_raw != ESMC_GGML_IQ4_XS && type_raw != ESMC_GGML_TQ1_0 &&
            type_raw != ESMC_GGML_TQ2_0) {
            return ESMC_ERR_INVALID_ARG;
        }
        info.type = static_cast<esmc_ggml_type_t>(type_raw);
        if (!tensor_byte_size(info.type, elems, &info.byte_size)) return ESMC_ERR_INVALID_ARG;
        const size_t copy_len = name.size() < 127 ? name.size() : 127;
        std::memcpy(info.name, name.data(), copy_len);
        g->tensor_index[info.name] = g->tensors.size();
        g->tensors.push_back(info);
    }

    const uint64_t data_base = align_up(cur.pos, g->alignment);
    if (data_base > g->mapped_size) return ESMC_ERR_INVALID_ARG;
    for (auto& info : g->tensors) {
        if (info.offset > g->mapped_size - data_base ||
            info.byte_size > g->mapped_size - data_base - info.offset) {
            return ESMC_ERR_INVALID_ARG;
        }
        info.data = g->base + data_base + info.offset;
    }
    return ESMC_OK;
}
