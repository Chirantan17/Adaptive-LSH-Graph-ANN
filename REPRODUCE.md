# Reproducibility Guide - Adaptive-LSH-Graph-ANN

## Hardware & Environment
- **CPU:** AMD Ryzen 7 5800H (8C/16T, AVX2/FMA)
- **OS:** Ubuntu (WSL2 on Windows 11)
- **Compiler:** `g++ 15.2.0` (`-O3 -march=native -mavx2 -mfma -funroll-loops`, OpenMP)
- **Build System:** CMake + Ninja

## One-Command Verification
```bash
bash scripts/verify_all.sh
```

## Manual Build & Benchmarks
```bash
cmake -S . -B build_wsl -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_wsl -j
./build_wsl/bench_hybrid_v3 data/siftsmall siftsmall results/siftsmall_v3_trace.csv 4
./build_wsl/bench_hybrid_v5_mt data/sift sift results/sift1m_v5_mt_trace.csv 128
./build_wsl/bench_hybrid_v5_mt data/gist gist results/gist1m_v5_mt_trace.csv 64
```

## Final v1.1.0 Ablations & End-to-End `perf stat`
```bash
# SIFT1M (M=31, 64 hubs, ef_build=200, ef_search=32..512) + end-to-end perf stat
perf stat -e cycles:u,instructions:u,L1-dcache-load-misses:u \
  ./build_wsl/bench_hybrid_v5_mt data/sift sift results/sift1m_v5_efb200_trace.csv 200 \
  2>&1 | tee results/sift1m_v5_efb200_perf.log

# GIST1M (M=31, 64 hubs, ef_build=128, ef_search=32..512)
./build_wsl/bench_hybrid_v5_mt data/gist gist results/gist1m_v5_efb128_trace.csv 128
```
*Note: `LLC-load-misses:u` reports `<not supported>` under WSL2; hardware counters reflect end-to-end execution (index build + multi-`ef` search).*
