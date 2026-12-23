#include "exact_smc_semantic.h"

#include <atomic>
#include <cstring>
#include <new>

namespace {

constexpr size_t kNameCap = 32;

std::atomic<uint64_t> g_live_nodes{0};

struct EnvNode {
    std::atomic<uint32_t> refcount{1};
    EnvNode* parent = nullptr;
    uint8_t is_tool = 0;
    esmc_type_t type = ESMC_TYPE_VOID;
    char name[kNameCap] = {0};

    EnvNode(EnvNode* p, uint8_t tool_flag, esmc_type_t t, const char* n)
        : refcount(1), parent(p), is_tool(tool_flag), type(t) {
        if (p != nullptr) {
            p->refcount.fetch_add(1, std::memory_order_relaxed);
        }
        const size_t len = std::strlen(n);
        const size_t copy_len = len < (kNameCap - 1) ? len : (kNameCap - 1);
        std::memcpy(name, n, copy_len);
        name[copy_len] = '\0';
        g_live_nodes.fetch_add(1, std::memory_order_relaxed);
    }

    EnvNode(const EnvNode&) = delete;
    EnvNode& operator=(const EnvNode&) = delete;
};

void retain_chain(EnvNode* node) {
    if (node != nullptr) {
        node->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

void release_chain(EnvNode* node) {
    while (node != nullptr) {
        if (node->refcount.fetch_sub(1, std::memory_order_acq_rel) != 1) {
            break;
        }
        EnvNode* next = node->parent;
        delete node;
        g_live_nodes.fetch_sub(1, std::memory_order_relaxed);
        node = next;
    }
}

bool valid_name(const char* name) {
    return name != nullptr && name[0] != '\0';
}

}

struct esmc_env_t {
    EnvNode* head = nullptr;
};

extern "C" esmc_status_t esmc_env_create(esmc_env_t** out_env) {
    if (out_env == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* env = new (std::nothrow) esmc_env_t();
    if (env == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    *out_env = env;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_env_fork(const esmc_env_t* src, esmc_env_t** out_env) {
    if (src == nullptr || out_env == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* copy = new (std::nothrow) esmc_env_t();
    if (copy == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    copy->head = src->head;
    retain_chain(copy->head);
    *out_env = copy;
    return ESMC_OK;
}

extern "C" void esmc_env_destroy(esmc_env_t* env) {
    if (env == nullptr) {
        return;
    }
    release_chain(env->head);
    delete env;
}

extern "C" esmc_status_t esmc_env_bind_symbol(
    esmc_env_t* env,
    const char* name,
    esmc_type_t type) {
    if (env == nullptr || !valid_name(name) || type == ESMC_TYPE_VOID) {
        return ESMC_ERR_INVALID_ARG;
    }
    EnvNode* node = new (std::nothrow) EnvNode(env->head, 0, type, name);
    if (node == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    EnvNode* old_head = env->head;
    env->head = node;
    release_chain(old_head);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_env_lookup_symbol(
    const esmc_env_t* env,
    const char* name,
    esmc_type_t* out_type) {
    if (env == nullptr || !valid_name(name) || out_type == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (const EnvNode* cur = env->head; cur != nullptr; cur = cur->parent) {
        if (cur->is_tool == 0 && std::strncmp(cur->name, name, kNameCap) == 0) {
            *out_type = cur->type;
            return ESMC_OK;
        }
    }
    return ESMC_ERR_NOT_FOUND;
}

extern "C" esmc_status_t esmc_env_allow_tool(esmc_env_t* env, const char* tool_name) {
    if (env == nullptr || !valid_name(tool_name)) {
        return ESMC_ERR_INVALID_ARG;
    }
    EnvNode* node = new (std::nothrow) EnvNode(env->head, 1, ESMC_TYPE_FN, tool_name);
    if (node == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    EnvNode* old_head = env->head;
    env->head = node;
    release_chain(old_head);
    return ESMC_OK;
}

extern "C" int esmc_env_lookup_tool(const esmc_env_t* env, const char* tool_name) {
    if (env == nullptr || !valid_name(tool_name)) {
        return 0;
    }
    for (const EnvNode* cur = env->head; cur != nullptr; cur = cur->parent) {
        if (cur->is_tool != 0 && std::strncmp(cur->name, tool_name, kNameCap) == 0) {
            return 1;
        }
    }
    return 0;
}

extern "C" uint64_t esmc_env_live_nodes(void) {
    return g_live_nodes.load(std::memory_order_acquire);
}
