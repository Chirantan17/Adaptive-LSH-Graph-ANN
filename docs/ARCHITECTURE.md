# Architecture — Adaptive-LSH-Graph-ANN

## Memory Layout (`alignas(64)`)
Every node in `FlatHybridGraphV5` is stored in a contiguous `std::vector<FlatNodeV5>` aligned to 64-byte cache lines:
- `uint32_t degree` (4 bytes)
- `uint32_t neighbors[31]` (124 bytes)
- **Total:** 128 bytes (exactly two 64-byte cache lines per node, zero false sharing during read-only query traversal).

## Distance Kernel & Prefetching
- L2 squared distance is computed with AVX2/FMA intrinsics (`l2_sq_avx2`).
- During beam search, the next neighbor's vector (`base.row(node.neighbors[j + 1])`) is prefetched with `__builtin_prefetch(..., 0, 1)` before computing the current distance to hide DRAM latency.

## Version Progression (V1 -> V5)
| Version | Entry Routing | Graph Construction | Degree Cap (`M`) | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **V1** | Multi-Probe LSH | LSH-only buckets | 15 | Fast build (`7.7 s` on SIFT1M), limited recall |
| **V2** | Multi-Probe LSH | NN-Descent | 15 | Improved local connectivity on SIFT10K |
| **V3 / V3-MT** | Multi-Probe LSH | 4-iter RNG-pruned NN-Descent (OpenMP) | 31 | `1.000` R@10 on SIFT10K, `0.513` on SIFT1M |
| **V4-MT** | Multi-Probe LSH | 2-iter beam refinement (OpenMP) | 31 | `40,553` QPS (16T, `ef=32`), capped by 8-vec LSH buckets |
| **V5-MT** | 64 Global Hubs | 2-pass beam + reverse-edge merge + RNG pruning | 31 | `0.782` R@10 on SIFT1M, `384.7 s` build, `27,436` QPS (16T) |

## Hardware & Build
- AMD Ryzen 7 5800H (8C/16T), WSL2 Ubuntu, `g++ 15.2.0`, `-O3 -march=native -mavx2 -mfma -funroll-loops`, OpenMP.
