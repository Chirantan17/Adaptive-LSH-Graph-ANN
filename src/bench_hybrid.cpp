#include "flat_graph.hpp"
#include "fvecs.hpp"
#include "hnswlib/hnswlib.h"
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
    std::string csv_path = argc > 3 ? argv[3] : "results/bench_trace.csv";
    std::size_t max_base = argc > 4 ? std::stoull(argv[4]) : 0;

    std::string base_path = data_dir + "/" + prefix + "_base.fvecs";
    std::string query_path = data_dir + "/" + prefix + "_query.fvecs";
    std::string gt_path = data_dir + "/" + prefix + "_groundtruth.ivecs";

    std::cout << "Loading dataset: " << prefix << " from " << data_dir << "...\n";
    auto base = load_fvecs(base_path, max_base);
    auto queries = load_fvecs(query_path);
    auto gt = load_ivecs(gt_path);
    std::cout << "Loaded base=" << base.n << "x" << base.d << ", queries=" << queries.n << ", gt_k=" << gt.d << "\n";

    std::ofstream csv(csv_path);
    csv << "dataset,method,ef,build_sec,recall_at_10,qps,p50_us,p99_us\n";

    // 1. Build Hybrid MP-LSH + alignas(64) FlatGraph
    auto t0 = std::chrono::steady_clock::now();
    FlatHybridGraph hybrid;
    hybrid.build(base, 15, 16, 4);
    double hybrid_build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(3) << "[Hybrid] Build time: " << hybrid_build_sec << " s\n";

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
            hybrid.search(base, queries.row(q), 10, ef, 32, 4, visited_gen, cur_gen, res);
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
        std::cout << "[Hybrid] ef=" << ef << " Recall@10=" << rec << " QPS=" << qps
                  << " p50=" << p50 << "us p99=" << p99 << "us\n";
        csv << prefix << ",hybrid_mplsh_flatgraph," << ef << "," << hybrid_build_sec << ","
            << rec << "," << qps << "," << p50 << "," << p99 << "\n";
    }

    // 2. Build hnswlib baseline
    hnswlib::L2Space space(base.d);
    auto h0 = std::chrono::steady_clock::now();
    hnswlib::HierarchicalNSW<float> hnsw(&space, base.n, 16, 200);
    for (std::size_t i = 0; i < base.n; ++i) {
        hnsw.addPoint(base.row(i), i);
    }
    double hnsw_build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
    std::cout << "[hnswlib] Build time: " << hnsw_build_sec << " s\n";

    for (std::size_t ef : efs) {
        hnsw.setEf(ef);
        double sum_rec = 0.0;
        std::vector<double> lats_us;
        lats_us.reserve(queries.n);
        auto qt0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < queries.n; ++q) {
            auto s0 = std::chrono::steady_clock::now();
            auto pq = hnsw.searchKnn(queries.row(q), 10);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count();
            lats_us.push_back(us);
            std::vector<std::pair<float, uint32_t>> hres;
            while (!pq.empty()) {
                hres.emplace_back(pq.top().first, static_cast<uint32_t>(pq.top().second));
                pq.pop();
            }
            sum_rec += compute_recall(hres, gt.row(q), 10);
        }
        double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - qt0).count();
        std::sort(lats_us.begin(), lats_us.end());
        double p50 = lats_us[lats_us.size() / 2];
        double p99 = lats_us[static_cast<std::size_t>(lats_us.size() * 0.99)];
        double rec = sum_rec / queries.n;
        double qps = queries.n / tot_sec;
        std::cout << "[hnswlib] ef=" << ef << " Recall@10=" << rec << " QPS=" << qps
                  << " p50=" << p50 << "us p99=" << p99 << "us\n";
        csv << prefix << ",hnswlib," << ef << "," << hnsw_build_sec << ","
            << rec << "," << qps << "," << p50 << "," << p99 << "\n";
    }

    std::cout << "Saved CSV trace to " << csv_path << "\n";
    return 0;
}
