#include "flat_graph_v3.hpp"
#include "fvecs.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

static double compute_recall(const std::vector<std::pair<float, uint32_t>>& res, const int32_t* gt, std::size_t k) {
    std::unordered_set<int32_t> gt_set;
    for (std::size_t i = 0; i < k; ++i) gt_set.insert(gt[i]);
    std::size_t hit = 0;
    for (std::size_t i = 0; i < std::min(k, res.size()); ++i) {
        if (gt_set.count(static_cast<int32_t>(res[i].second))) ++hit;
    }
    return static_cast<double>(hit) / static_cast<double>(k);
}

int main(int argc, char** argv) {
    std::string data_dir = argc > 1 ? argv[1] : "data/siftsmall";
    std::string prefix = argc > 2 ? argv[2] : "siftsmall";
    std::string csv_path = argc > 3 ? argv[3] : "results/bench_v3_trace.csv";
    std::size_t nnd_iters = argc > 4 ? std::stoull(argv[4]) : 4;

    auto base = load_fvecs(data_dir + "/" + prefix + "_base.fvecs");
    auto queries = load_fvecs(data_dir + "/" + prefix + "_query.fvecs");
    auto gt = load_ivecs(data_dir + "/" + prefix + "_groundtruth.ivecs");
    std::cout << "[v3] Loaded " << prefix << " base=" << base.n << "x" << base.d << ", queries=" << queries.n << "\n";

    auto t0 = std::chrono::steady_clock::now();
    FlatHybridGraphV3 g;
    g.build(base, 31, 14, 6, nnd_iters);
    double build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(3) << "[HybridV3] Build time (" << nnd_iters << " iters, M=31, RNG-pruned): " << build_sec << " s\n";

    std::ofstream csv(csv_path);
    csv << "dataset,method,ef,build_sec,recall_at_10,qps,p50_us,p99_us\n";

    std::vector<uint32_t> visited_gen(base.n, 0);
    uint32_t cur_gen = 0;
    std::vector<std::pair<float, uint32_t>> res;

    std::vector<std::size_t> efs = {32, 64, 128, 256};
    for (std::size_t ef : efs) {
        double sum_rec = 0.0;
        std::vector<double> lats_us;
        lats_us.reserve(queries.n);
        auto qt0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < queries.n; ++q) {
            ++cur_gen;
            auto s0 = std::chrono::steady_clock::now();
            g.search(base, queries.row(q), 10, ef, 32, 4, visited_gen, cur_gen, res);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count();
            lats_us.push_back(us);
            sum_rec += compute_recall(res, gt.row(q), 10);
        }
        double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - qt0).count();
        std::sort(lats_us.begin(), lats_us.end());
        double p50 = lats_us[lats_us.size() / 2];
        double p99 = lats_us[static_cast<std::size_t>(lats_us.size() * 0.99)];
        double rec = sum_rec / queries.n;
        double qps = queries.n / tot_sec;
        std::cout << "[HybridV3] ef=" << ef << " Recall@10=" << rec << " QPS=" << qps
                  << " p50=" << p50 << "us p99=" << p99 << "us\n";
        csv << prefix << ",hybrid_v3_rng_m31," << ef << "," << build_sec << ","
            << rec << "," << qps << "," << p50 << "," << p99 << "\n";
    }
    return 0;
}
