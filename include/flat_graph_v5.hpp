#pragma once
#include "fvecs.hpp"
#include "simd_dist.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <queue>
#include <random>
#include <utility>
#include <vector>

struct alignas(64) FlatNodeV5 {
    uint32_t degree = 0;
    uint32_t neighbors[31]; // 128B (2 exact 64B cache lines)
};
static_assert(sizeof(FlatNodeV5) == 128, "FlatNodeV5 must fit in two 64B cache lines");

// V5: Single-layer NSW/HNSW-quality flat graph built with OpenMP-parallel greedy insertion + RNG pruning + multi-hub seeding
class FlatHybridGraphV5 {
public:
    static constexpr uint32_t MAX_DEG = 31;
    std::size_t n_ = 0;
    std::size_t d_ = 0;
    std::vector<FlatNodeV5> nodes_;
    std::vector<uint32_t> hubs_; // Well-spread seed entry points

    void select_diverse(const MatrixF& base, std::size_t node_id,
                        std::vector<std::pair<float, uint32_t>>& cand,
                        std::size_t M, FlatNodeV5& out) const {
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

    // Standard beam search from global hubs (no LSH 8-vector bucket bottleneck)
    void search_from_hubs(const MatrixF& base, const float* q, std::size_t k, std::size_t ef,
                          std::vector<uint32_t>& visited_gen, uint32_t cur_gen,
                          std::vector<std::pair<float, uint32_t>>& results) const {
        using Pair = std::pair<float, uint32_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        std::priority_queue<Pair> top_res;

        for (uint32_t id : hubs_) {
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

            const FlatNodeV5& node = nodes_[cid];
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

    void build(const MatrixF& base, std::size_t M = 31, std::size_t ef_build = 128, std::size_t n_hubs = 64) {
        n_ = base.n;
        d_ = base.d;
        M = std::min<std::size_t>(M, MAX_DEG);
        nodes_.assign(n_, FlatNodeV5{});

        // Deterministic well-spread hubs covering the full [0, n_) range
        hubs_.clear();
        std::size_t step = std::max<std::size_t>(1, n_ / n_hubs);
        for (std::size_t i = 0; i < n_ && hubs_.size() < n_hubs; i += step) {
            hubs_.push_back(static_cast<uint32_t>(i));
        }

        // Phase 0: Initialize every node with 32 deterministic random neighbors across full dataset
        #pragma omp parallel
        {
            std::vector<std::pair<float, uint32_t>> cand;
            cand.reserve(64);
            #pragma omp for schedule(static, 1024)
            for (std::size_t i = 0; i < n_; ++i) {
                const float* vi = base.row(i);
                cand.clear();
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

        // Phase 1 & 2: Two parallel beam-search refinement passes from full-coverage hubs + reverse edges
        std::vector<FlatNodeV5> next_nodes(n_);
        std::vector<std::vector<uint32_t>> rev(n_);
        for (int iter = 0; iter < 2; ++iter) {
            for (auto& r : rev) r.clear();
            for (std::size_t i = 0; i < n_; ++i) {
                const auto& node = nodes_[i];
                for (uint32_t j = 0; j < node.degree; ++j) {
                    uint32_t nb = node.neighbors[j];
                    if (rev[nb].size() < 48) rev[nb].push_back(static_cast<uint32_t>(i));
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
                    search_from_hubs(base, vi, ef_build, ef_build, vis, gen, cand);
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
};
