#include "exact_smc_tree_spec.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

namespace {

struct BeamEntry {
    double cum_prob;
    uint32_t node_idx;
    uint32_t depth;
    bool operator<(const BeamEntry& o) const {
        if (cum_prob != o.cum_prob) return cum_prob < o.cum_prob;
        return depth > o.depth;
    }
};

}

extern "C" esmc_status_t esmc_tree_build_adaptive_draft(
    uint32_t root_token, size_t vocab_size, const float* draft_probs,
    uint32_t max_depth, uint32_t max_nodes, uint32_t max_branch,
    esmc_spec_tree_t* out_tree, float* out_node_draft_q) {
    if (!draft_probs || !out_tree || !out_node_draft_q || vocab_size == 0 ||
        max_depth == 0 || max_nodes < 2 || max_nodes > ESMC_TREE_MAX_NODES || max_branch == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<uint32_t> top_toks;
    top_toks.reserve(vocab_size);
    for (size_t v = 0; v < vocab_size; ++v) {
        if (std::isfinite(draft_probs[v]) && draft_probs[v] > 0.0f) {
            top_toks.push_back(static_cast<uint32_t>(v));
        }
    }
    std::sort(top_toks.begin(), top_toks.end(), [&](uint32_t a, uint32_t b) {
        return draft_probs[a] > draft_probs[b];
    });
    const size_t b_cnt = std::min<size_t>(max_branch, top_toks.size());
    if (b_cnt == 0) return ESMC_ERR_INVALID_ARG;

    esmc_spec_tree_t tree{};
    std::fill_n(out_node_draft_q, ESMC_TREE_MAX_NODES, 0.0f);
    tree.num_nodes = 1u;
    tree.parent[0] = -1;
    tree.token_id[0] = root_token;
    out_node_draft_q[0] = 1.0f;

    uint32_t spine_parent = 0u;
    double spine_prob = 1.0;
    const uint32_t top0 = top_toks[0];
    std::vector<uint32_t> node_child_count(max_nodes, 0u);
    std::vector<double> node_cum_prob(max_nodes, 0.0);
    node_cum_prob[0] = 1.0;
    const uint32_t spine_len = std::min(max_depth, max_nodes - 1u);
    for (uint32_t d = 1u; d <= spine_len; ++d) {
        const uint32_t nid = tree.num_nodes++;
        tree.parent[nid] = static_cast<int32_t>(spine_parent);
        tree.token_id[nid] = top0;
        out_node_draft_q[nid] = draft_probs[top0];
        spine_prob *= double(draft_probs[top0]);
        node_cum_prob[nid] = spine_prob;
        node_child_count[spine_parent] = 1u;
        spine_parent = nid;
    }

    std::priority_queue<BeamEntry> pq;
    for (uint32_t n = 0u; n < tree.num_nodes; ++n) {
        if (n < max_depth && b_cnt > node_child_count[n]) {
            const uint32_t next_tok = top_toks[node_child_count[n]];
            pq.push({node_cum_prob[n] * double(draft_probs[next_tok]), n, n});
        }
    }
    while (tree.num_nodes < max_nodes && !pq.empty()) {
        const BeamEntry top = pq.top();
        pq.pop();
        const uint32_t p = top.node_idx;
        const uint32_t k = node_child_count[p];
        if (k >= b_cnt || top.depth >= max_depth) continue;
        const uint32_t tok = top_toks[k];
        const uint32_t nid = tree.num_nodes++;
        tree.parent[nid] = static_cast<int32_t>(p);
        tree.token_id[nid] = tok;
        out_node_draft_q[nid] = draft_probs[tok];
        const double cp = node_cum_prob[p] * double(draft_probs[tok]);
        node_cum_prob[nid] = cp;
        node_child_count[p] = k + 1u;
        if (k + 1u < b_cnt) {
            pq.push({node_cum_prob[p] * double(draft_probs[top_toks[k + 1u]]), p, top.depth});
        }
        if (top.depth + 1u < max_depth) {
            pq.push({cp * double(draft_probs[top_toks[0]]), nid, top.depth + 1u});
        }
    }
    const esmc_status_t rc = esmc_tree_build_masks(&tree);
    if (rc != ESMC_OK) return rc;
    *out_tree = tree;
    return ESMC_OK;
}
