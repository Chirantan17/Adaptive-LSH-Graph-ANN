#pragma once
#include "fvecs.hpp"
#include "lsh_router.hpp"
#include "simd_dist.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <queue>
#include <utility>
#include <vector>

struct alignas(64) FlatNode {
    uint32_t degree = 0;
    uint32_t neighbors[15]; // 16 * 4B = 64B exact single cache line!
};
static_assert(sizeof(FlatNode) == 64, "FlatNode must fit in one 64B cache line");

class FlatHybridGraph {
public:
    static constexpr uint32_t MAX_DEG = 15;
    std::size_t n_ = 0;
    std::size_t d_ = 0;
    std::vector<FlatNode> nodes_;
    LSHRouter router_;

    void build(const MatrixF& base, std::size_t M = 15, std::size_t lsh_k = 16, std::size_t lsh_L = 4) {
        n_ = base.n;
        d_ = base.d;
        M = std::min<std::size_t>(M, MAX_DEG);
        nodes_.assign(n_, FlatNode{});

        router_.build(base, lsh_k, lsh_L, 42);

        // Parallel kNN-graph initialization seeded by MP-LSH router + random long-range links
        #pragma omp parallel
        {
            std::vector<uint32_t> entries;
            entries.reserve(64);
            std::vector<std::pair<float, uint32_t>> cand;
            cand.reserve(128);

            #pragma omp for schedule(dynamic, 256)
            for (std::size_t i = 0; i < n_; ++i) {
                const float* vi = base.row(i);
                router_.get_entry_points(vi, 48, 4, entries);

                cand.clear();
                for (uint32_t id : entries) {
                    if (id == i) continue;
                    float dist = l2_sq_avx2(vi, base.row(id), d_);
                    cand.emplace_back(dist, id);
                }

                // Ensure connectivity even for sparse buckets using deterministic strided neighbors
                uint32_t stride = static_cast<uint32_t>((i * 2654435761u) % std::max<std::size_t>(1, n_));
                for (std::size_t s = 0; s < 16; ++s) {
                    uint32_t id = static_cast<uint32_t>((stride + s * 997) % n_);
                    if (id == i) continue;
                    float dist = l2_sq_avx2(vi, base.row(id), d_);
                    cand.emplace_back(dist, id);
                }

                std::sort(cand.begin(), cand.end());
                auto& node = nodes_[i];
                node.degree = 0;
                uint32_t prev = std::numeric_limits<uint32_t>::max();
                for (const auto& [dist, id] : cand) {
                    if (id == prev) continue;
                    prev = id;
                    node.neighbors[node.degree++] = id;
                    if (node.degree >= M) break;
                }
            }
        }
    }

    // Best-first beam search seeded by MP-LSH entry points
    void search(const MatrixF& base, const float* q, std::size_t k, std::size_t ef,
                std::size_t lsh_entries, std::size_t lsh_probes,
                std::vector<uint32_t>& visited_gen, uint32_t cur_gen,
                std::vector<std::pair<float, uint32_t>>& results) const {
        using Pair = std::pair<float, uint32_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        std::priority_queue<Pair> top_res;

        thread_local std::vector<uint32_t> entries;
        router_.get_entry_points(q, lsh_entries, lsh_probes, entries);
        if (entries.empty()) entries.push_back(0);

        for (uint32_t id : entries) {
            if (visited_gen[id] == cur_gen) continue;
            visited_gen[id] = cur_gen;
            float dist = l2_sq_avx2(q, base.row(id), d_);
            candidates.emplace(dist, id);
            top_res.emplace(dist, id);
            if (top_res.size() > ef) top_res.pop();
        }

        while (!candidates.empty()) {
            auto [cdist, cid] = candidates.top();
            candidates.pop();
            if (top_res.size() >= ef && cdist > top_res.top().first) break;

            const FlatNode& node = nodes_[cid];
            for (uint32_t j = 0; j < node.degree; ++j) {
                uint32_t nid = node.neighbors[j];
                if (visited_gen[nid] == cur_gen) continue;
                visited_gen[nid] = cur_gen;
                float ndist = l2_sq_avx2(q, base.row(nid), d_);
                if (top_res.size() < ef || ndist < top_res.top().first) {
                    candidates.emplace(ndist, nid);
                    top_res.emplace(ndist, nid);
                    if (top_res.size() > ef) top_res.pop();
                }
            }
        }

        results.clear();
        while (!top_res.empty()) {
            results.push_back(top_res.top());
            top_res.pop();
        }
        std::sort(results.begin(), results.end());
        if (results.size() > k) results.resize(k);
    }
};
