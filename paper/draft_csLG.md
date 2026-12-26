# Cache-Aligned Single-Layer Proximity Graphs with Multi-Hub Seeding and RNG Diversity Pruning

**Target Category:** `cs.LG` (arXiv)
**Faculty Endorser:** Prof. Nikumani Choudhury, BITS Pilani, Hyderabad Campus
**Hardware:** AMD Ryzen 7 5800H (8C/16T), WSL2 Ubuntu, g++ 15.2.0, AVX2/FMA, OpenMP

## Abstract
Approximate Nearest Neighbor (ANN) search at million-vector scale is dominated by irregular memory access and index construction latency. We present a C++20 single-layer proximity graph engine utilizing 64-byte cache-line-aligned adjacency records (`alignas(64)`), explicit software prefetching, AVX2/FMA L2 distance kernels, and OpenMP-parallel NN-Descent / beam-search refinement with Relative Neighborhood Graph (RNG) diversity pruning. Evaluated against `hnswlib` on INRIA SIFT10K, SIFT1M (1M x 128D), and GIST1M (1M x 960D), our ablation isolates the exact impact of LSH bucket caps, 2-hop NN-Descent, reverse-edge merging, and RNG pruning on build time, Recall@10, single-/multi-thread QPS, and p99 tail latency.

## Key Experimental Results (Auto-Synced from `EXPERIMENT_LOG.md`)
- **SIFT10K (`siftsmall`):** HybridV3 (M=31, RNG-pruned) builds in **0.408 s** vs. `hnswlib` **0.889 s**, reaching **1.000 Recall@10** at `ef=64`.
- **SIFT1M (1M x 128D):** HybridV1 (`0.052 -> 0.112 R@10`, `7.7 s`) -> HybridV3-MT (`0.333 -> 0.513 R@10`, `41.6 s`, `32,943 QPS` @ 16T) -> HybridV5-MT (`0.534 -> 0.782 R@10`, `384.7 s`, `27,436 QPS` @ 16T). Baseline `hnswlib` builds in **515.026 s** (`0.903 -> 0.997 R@10`, `8,407 QPS` @ 1T).
- **GIST1M (1M x 960D):** HybridV5-MT (`0.161 -> 0.407 R@10`, `819.1 s` build, `5,590 QPS` @ 16T, `ef=32`).

## Next Steps
1. Fill in `HybridV5-MT` SIFT1M numbers and `GIST1M` table from `results/paper_tables.tex`.
2. Add `figures/sift1m_comparison.png` and `figures/gist1m_comparison.png`.
3. Include `perf stat` IPC / cache-miss / branch-miss breakdown.

