#include "flat_graph_v3.hpp"
#include "fvecs.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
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
    std::string csv_path = argc > 3 ? argv[3] : "results/bench_v3_mt_trace.csv";
    std::size_t nnd_iters = argc > 4 ? std::stoull(argv[4]) : 4;
    int threads = argc > 5 ? std::stoi(argv[5]) : omp_get_max_threads();

    auto base = load_fvecs(data_dir + "/" + prefix + "_base.fvecs");
    auto queries = load_fvecs(data_dir + "/" + prefix + "_query.fvecs");
    auto gt = load_ivecs(data_dir + "/" + prefix + "_groundtruth.ivecs");
    std::cout << "[v3-MT] Loaded " << prefix << " base=" << base.n << "x" << base.d
              << ", queries=" << queries.n << ", threads=" << threads << "\n";

    auto t0 = std::chrono::steady_clock::now();
    FlatHybridGraphV3 g;
    g.build(base, 31, 14, 6, nnd_iters);
    double build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(3) << "[HybridV3-MT] Build time: " << build_sec << " s\n";

    std::ofstream csv(csv_path);
    csv << "dataset,method,ef,threads,build_sec,recall_at_10,qps_1t,qps_mt,p50_us,p99_us\n";

    std::vector<std::size_t> efs = {32, 64, 128, 256};
    std::vector<uint32_t> visited_1t(base.n, 0);
    uint32_t gen_1t = 0;
    std::vector<std::pair<float, uint32_t>> res_1t;

    for (std::size_t ef : efs) {
        // 1. Single-thread latency + Recall@10
        double sum_rec = 0.0;
        std::vector<double> lats_us(queries.n);
        auto qt0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < queries.n; ++q) {
            ++gen_1t;
            auto s0 = std::chrono::steady_clock::now();
            g.search(base, queries.row(q), 10, ef, 32, 4, visited_1t, gen_1t, res_1t);
            lats_us[q] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count();
            sum_rec += compute_recall(res_1t, gt.row(q), 10);
        }
        double sec_1t = std::chrono::duration<double>(std::chrono::steady_clock::now() - qt0).count();
        std::sort(lats_us.begin(), lats_us.end());
        double p50 = lats_us[lats_us.size() / 2];
        double p99 = lats_us[static_cast<std::size_t>(lats_us.size() * 0.99)];
        double rec = sum_rec / queries.n;
        double qps_1t = queries.n / sec_1t;

        // 2. Multi-thread max QPS
        auto mt0 = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(threads)
        {
            std::vector<uint32_t> vis(base.n, 0);
            uint32_t gen = 0;
            std::vector<std::pair<float, uint32_t>> res;
            #pragma omp for schedule(dynamic, 32)
            for (std::size_t q = 0; q < queries.n; ++q) {
                ++gen;
                g.search(base, queries.row(q), 10, ef, 32, 4, vis, gen, res);
            }
        }
        double sec_mt = std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
        double qps_mt = queries.n / sec_mt;

        std::cout << "[HybridV3-MT] ef=" << ef << " Recall@10=" << rec
                  << " QPS(1T)=" << qps_1t << " QPS(" << threads << "T)=" << qps_mt
                  << " p50=" << p50 << "us p99=" << p99 << "us\n";
        csv << prefix << ",hybrid_v3_rng_m31," << ef << "," << threads << "," << build_sec << ","
            << rec << "," << qps_1t << "," << qps_mt << "," << p50 << "," << p99 << "\n";
    }
    return 0;
}
