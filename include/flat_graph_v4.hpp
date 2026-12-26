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

struct alignas(64) FlatNodeV4 {
    uint32_t degree = 0;
    uint32_t neighbors[31]; // 128B (2 exact 64B cache lines)
};
static_assert(sizeof(FlatNodeV4) == 128, "FlatNodeV4 must fit in two 64B cache lines");

// V4: Flat single-layer proximity graph built with 1-pass LSH seeding + multi-round expanded beam NN-Descent (ef_build=64)
class FlatHybridGraphV4 {
public:
    static constexpr uint32_t MAX_DEG = 31;
    std::size_t n_ = 0;
    std::size_t d_ = 0;
    std::vector<FlatNodeV4> nodes_;
    LSHRouter router_;

    void select_diverse(const MatrixF& base, std::size_t node_id,
                        std::vector<std::pair<float, uint32_t>>& cand,
                        std::size_t M, FlatNodeV4& out) const {
        std::sort(cand.begin(), cand.end());
        out.degree = 0;
        uint32_t prev = std::numeric_limits<uint32_t>::max();
        std::vector<uint32_t> skipped;
        skipped.reserve(M);
        for (const auto& [dist_q, cid] : cand) {
            if (cid == prev || cid == node_id) continue;
            prev = cid;
            bool occluded = false;
            const float* vc = base.row(cid);
            for (uint32_t j = 0; j < out.degree; ++j) {
                if (l2_sq_avx2(vc, base.row(out.neighbors[j]), d_) < dist_q) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) {
                out.neighbors[out.degree++] = cid;
                if (out.degree >= M) return;
            } else if (skipped.size() < M) {
                skipped.push_back(cid);
            }
        }
        for (uint32_t sid : skipped) {
            if (out.degree >= M) break;
            out.neighbors[out.degree++] = sid;
        }
    }

    void build(const MatrixF& base, std::size_t M = 31, std::size_t ef_build = 64,
               std::size_t lsh_k = 14, std::size_t lsh_L = 8, std::size_t refine_iters = 2) {
        n_ = base.n;
        d_ = base.d;
        M = std::min<std::size_t>(M, MAX_DEG);
        nodes_.assign(n_, FlatNodeV4{});
        router_.build(base, lsh_k, lsh_L, 42);

        // Pass 0: Bootstrap random + LSH-seeded graph
        #pragma omp parallel
        {
            std::vector<uint32_t> entries;
            entries.reserve(64);
            std::vector<std::pair<float, uint32_t>> cand;
            cand.reserve(128);

            #pragma omp for schedule(dynamic, 512)
            for (std::size_t i = 0; i < n_; ++i) {
                const float* vi = base.row(i);
                router_.get_entry_points(vi, 64, 4, entries);
                cand.clear();
                for (uint32_t id : entries) {
                    if (id == i) continue;
                    cand.emplace_back(l2_sq_avx2(vi, base.row(id), d_), id);
                }
                uint32_t seed = static_cast<uint32_t>(i * 2654435761u + 12345u);
                for (std::size_t s = 0; s < 32; ++s) {
                    seed = seed * 1664525u + 1013904223u;
                    uint32_t id = seed % static_cast<uint32_t>(n_);
                    if (id == i) continue;
                    cand.emplace_back(l2_sq_avx2(vi, base.row(id), d_), id);
                }
                select_diverse(base, i, cand, M, nodes_[i]);
            }
        }

        // Refinement passes: beam search from LSH entries + reverse-edge merge
        std::vector<FlatNodeV4> next_nodes(n_);
        std::vector<std::vector<uint32_t>> rev(n_);
        for (std::size_t iter = 0; iter < refine_iters; ++iter) {
            for (auto& r : rev) r.clear();
            for (std::size_t i = 0; i < n_; ++i) {
                const auto& node = nodes_[i];
                for (uint32_t j = 0; j < node.degree; ++j) {
                    uint32_t nb = node.neighbors[j];
                    if (rev[nb].size() < 32) rev[nb].push_back(static_cast<uint32_t>(i));
                }
            }

            #pragma omp parallel
            {
                std::vector<uint32_t> vis(n_, 0);
                uint32_t gen = 0;
                std::vector<std::pair<float, uint32_t>> cand;
                cand.reserve(ef_build + 64);

                #pragma omp for schedule(dynamic, 256)
                for (std::size_t i = 0; i < n_; ++i) {
                    ++gen;
                    const float* vi = base.row(i);
                    search(base, vi, ef_build, ef_build, 32, 4, vis, gen, cand);
                    for (uint32_t r : rev[i]) {
                        if (r != i && vis[r] != gen) {
                            cand.emplace_back(l2_sq_avx2(vi, base.row(r), d_), r);
                        }
                    }
                    select_diverse(base, i, cand, M, next_nodes[i]);
                }
            }
            nodes_.swap(next_nodes);
        }
    }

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

            const FlatNodeV4& node = nodes_[cid];
            for (uint32_t j = 0; j < node.degree; ++j) {
                uint32_t nid = node.neighbors[j];
                if (visited_gen[nid] == cur_gen) continue;
                if (j + 1 < node.degree) {
                    __builtin_prefetch(base.row(node.neighbors[j + 1]), 0, 1);
                }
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
