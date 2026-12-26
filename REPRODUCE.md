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
