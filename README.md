# Adaptive-LSH-Graph-ANN

[![C++20 Build Check](https://github.com/Chirantan17/Adaptive-LSH-Graph-ANN/actions/workflows/ci.yml/badge.svg)](https://github.com/Chirantan17/Adaptive-LSH-Graph-ANN/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

High-performance C++20 single-layer proximity graph engine featuring 64-byte cache-line-aligned nodes (`alignas(64)`), explicit software prefetching, AVX2/FMA L2 distance kernels, RNG-style diversity pruning, and OpenMP-parallel construction and query execution.

**Hardware:** AMD Ryzen 7 5800H (8C/16T), WSL2 Ubuntu, `g++ 15.2.0`, AVX2/FMA, OpenMP.

## Verified Results

### SIFT1M (1,000,000 x 128D)
| Engine | Build Time | R@10 (ef=32) | R@10 (ef=64) | R@10 (ef=128) | R@10 (ef=256) | QPS (1T / 16T, ef=32) | p99 (ef=256) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HybridV1** (LSH-only, M=15) | 7.7 s | 0.052 | 0.069 | 0.088 | 0.112 | 16,578 / — | 678.4 us |
| **HybridV3-MT** (4-iter NN-Descent, M=31) | 41.6 s | 0.333 | 0.392 | 0.453 | 0.513 | 8,619 / 32,943 | 1,368.4 us |
| **HybridV4-MT** (2-iter beam, M=31) | 68.3 s | 0.226 | 0.266 | 0.308 | 0.354 | 8,872 / 40,553 | 1,085.2 us |
| **HybridV5-MT** (64-hub + RNG, M=31) | **384.7 s** | **0.534** | **0.629** | **0.712** | **0.782** | 8,111 / **27,436** | **1,294.6 us** |
| **hnswlib** (baseline, M=16, efC=200) | 515.0 s | 0.903 | 0.963 | 0.989 | 0.997 | 8,407 / — | 1,574.8 us |

### SIFT10K (`siftsmall`)
- **HybridV3** (RNG-pruned, M=31): **0.408 s** build, **0.988 R@10** (ef=32) -> **1.000 R@10** (ef=64)
- **hnswlib** (M=16, efC=200): **0.889 s** build, **0.993 R@10** (ef=32) -> **1.000 R@10** (ef=128)

### GIST1M (1,000,000 x 960D)
| Engine | Build Time | R@10 (ef=32) | R@10 (ef=64) | R@10 (ef=128) | R@10 (ef=256) | QPS (1T / 16T, ef=32) | p99 (ef=256) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HybridV5-MT** (64-hub + RNG, M=31, efC=64) | 819.1 s | 0.161 | 0.225 | 0.312 | 0.407 | 1,819 / 5,590 | 3,717.4 us |

### Plots
![SIFT1M Comparison](figures/sift1m_comparison.png)
![SIFT1M 1T vs 16T Scaling](figures/sift1m_1t_vs_16t_scaling.png)
![GIST1M Comparison](figures/gist1m_comparison.png)

## Build (WSL2 Ubuntu)
```bash
cmake -S . -B build_wsl -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_wsl -j
```

## Benchmarks
- **SIFT10K:** `./build_wsl/bench_hybrid_v3 data/siftsmall siftsmall results/siftsmall_v3_trace.csv 4`
- **SIFT1M:** `./build_wsl/bench_hybrid_v5_mt data/sift sift results/sift1m_v5_mt_trace.csv 128`
- **GIST1M:** `./scripts/run_gist1m.ps1`

See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) and [`results/paper_tables.tex`](results/paper_tables.tex) for full logs and LaTeX tables.

### SIFT1M Apples-to-Apples Ablation (`ef_build=200` vs. `hnswlib` `efC=200`)
| Engine | Build (s) | R@10 (ef=32) | R@10 (ef=64) | R@10 (ef=128) | R@10 (ef=256) | R@10 (ef=512) | QPS 1T/16T (ef=32) | p99 (ef=256) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HybridV5-MT** (M=31, 64 hubs, ef_build=200) | **331.5** | 0.639 | 0.723 | 0.792 | 0.846 | 0.886 | 7,279 / **27,114** | **1,376.6 ?s** |
| hnswlib (M=16, efC=200) | 515.0 | 0.903 | 0.963 | 0.989 | 0.997 | --- | 8,407 / --- | 1,574.8 ?s |

*End-to-end WSL2 `perf stat` (`HybridV5-MT`, build + multi-`ef` search): `14.76T` `cycles:u`, `2.28T` `instructions:u` (~`0.154` IPC), `158.68B` `L1-dcache-load-misses:u` (`391.99 s` elapsed; `LLC-load-misses:u` unsupported in WSL2).*
### GIST1M Ablation (`ef_build=128`, `M=31`, 64 hubs)
| Engine | Build (s) | R@10 (ef=32) | R@10 (ef=64) | R@10 (ef=128) | R@10 (ef=256) | R@10 (ef=512) | QPS 1T/16T (ef=32) | p99 (ef=256) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HybridV5-MT** (ef_build=128) | 1,495.8 | 0.2830 | 0.3681 | 0.4636 | 0.5634 | 0.6629 | 2,156 / 6,506 | 3,021.3 ?s |
