#pragma once
#include "fvecs.hpp"
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

// Mean-centered Multi-Probe SimHash Router for O(1) entry-point selection
class LSHRouter {
public:
    std::size_t d_ = 0;
    std::size_t k_bits_ = 16;
    std::size_t n_tables_ = 4;
    std::vector<float> mean_;
    std::vector<std::vector<float>> hyperplanes_; // [L][k * d]
    std::vector<std::vector<std::vector<uint32_t>>> tables_; // [L][1 << k]

    void build(const MatrixF& base, std::size_t k_bits = 16, std::size_t n_tables = 4, uint32_t seed = 42) {
        d_ = base.d;
        k_bits_ = k_bits;
        n_tables_ = n_tables;
        std::size_t num_buckets = std::size_t{1} << k_bits_;

        // Compute mean vector for mean-centering
        mean_.assign(d_, 0.0f);
        for (std::size_t i = 0; i < base.n; ++i) {
            const float* v = base.row(i);
            for (std::size_t j = 0; j < d_; ++j) mean_[j] += v[j];
        }
        float inv_n = 1.0f / static_cast<float>(base.n);
        for (std::size_t j = 0; j < d_; ++j) mean_[j] *= inv_n;

        // Random Gaussian hyperplanes
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        hyperplanes_.assign(n_tables_, std::vector<float>(k_bits_ * d_));
        for (std::size_t t = 0; t < n_tables_; ++t) {
            for (auto& w : hyperplanes_[t]) w = nd(rng);
        }

        // Populate buckets (cap per bucket to keep entry-point scan O(1))
        tables_.assign(n_tables_, std::vector<std::vector<uint32_t>>(num_buckets));
        for (std::size_t i = 0; i < base.n; ++i) {
            const float* v = base.row(i);
            for (std::size_t t = 0; t < n_tables_; ++t) {
                uint32_t h = compute_hash(v, t);
                if (tables_[t][h].size() < 8) {
                    tables_[t][h].push_back(static_cast<uint32_t>(i));
                }
            }
        }
    }

    inline uint32_t compute_hash(const float* v, std::size_t t, float* margins = nullptr) const {
        uint32_t code = 0;
        const float* hp = hyperplanes_[t].data();
        for (std::size_t b = 0; b < k_bits_; ++b) {
            const float* w = hp + b * d_;
            float dot = 0.0f;
            for (std::size_t j = 0; j < d_; ++j) dot += (v[j] - mean_[j]) * w[j];
            if (dot >= 0.0f) code |= (uint32_t{1} << b);
            if (margins) margins[b] = dot >= 0.0f ? dot : -dot;
        }
        return code;
    }

    // Collect up to max_entries candidate entry points using 1-bit flip multi-probing
    void get_entry_points(const float* q, std::size_t max_entries, std::size_t probes_per_table,
                          std::vector<uint32_t>& out) const {
        out.clear();
        std::vector<float> margins(k_bits_);
        std::vector<std::size_t> order(k_bits_);
        for (std::size_t b = 0; b < k_bits_; ++b) order[b] = b;

        for (std::size_t t = 0; t < n_tables_ && out.size() < max_entries; ++t) {
            uint32_t h = compute_hash(q, t, margins.data());
            for (uint32_t id : tables_[t][h]) {
                out.push_back(id);
                if (out.size() >= max_entries) return;
            }
            if (probes_per_table > 1) {
                std::partial_sort(order.begin(), order.begin() + std::min(probes_per_table - 1, k_bits_), order.end(),
                                  [&](std::size_t a, std::size_t b) { return margins[a] < margins[b]; });
                for (std::size_t p = 0; p + 1 < probes_per_table && p < k_bits_; ++p) {
                    uint32_t hp = h ^ (uint32_t{1} << order[p]);
                    for (uint32_t id : tables_[t][hp]) {
                        out.push_back(id);
                        if (out.size() >= max_entries) return;
                    }
                }
            }
        }
    }
};
