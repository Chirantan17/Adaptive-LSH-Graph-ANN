# Hybrid ANN Engine — Experiment Log

**Hardware:** Lenovo Legion 5 Pro (AMD Ryzen 7 5800H 8C/16T, WSL2 Ubuntu, g++ 15.2.0, AVX2/FMA, OpenMP)
**Datasets:** SIFT10K (`siftsmall`), SIFT1M (`1,000,000 x 128D`), GIST1M (`1,000,000 x 960D`)

## SIFT10K (`siftsmall`) Ablation
- **HybridV1** (LSH-only, M=15): build `0.090 s`, R@10 `0.680` (ef=32) -> `0.909` (ef=256)
- **HybridV2** (NN-Descent, M=15): build `0.182 s`, R@10 `0.813` (ef=32) -> `0.929` (ef=256)
- **HybridV3** (RNG-pruned, M=31): build `0.408 s`, R@10 `0.988` (ef=32) -> **`1.000`** (ef=64)
- **hnswlib** (M=16, efC=200): build `0.889 s`, R@10 `0.993` (ef=32) -> `1.000` (ef=128)

## SIFT1M (`1,000,000 x 128D`)
- **HybridV1**: build `7.668 s`, R@10 `0.052` (ef=32) -> `0.112` (ef=256)
- **HybridV3-MT**: build `41.619 s`, R@10 `0.333` (ef=32) -> `0.513` (ef=256), QPS(16T) `32,942.7` (ef=32)
- **HybridV4-MT**: build `68.291 s`, R@10 `0.226` (ef=32) -> `0.354` (ef=256), QPS(16T) `40,553.4` (ef=32)
- **hnswlib**: build `515.026 s`, R@10 `0.903` (ef=32) -> `0.997` (ef=256), QPS(1T) `8,407.3` (ef=32)
- **HybridV5-MT** (64-hub + RNG, M=31, efC=128): build `384.677 s`, R@10 `0.534` (ef=32) -> `0.782` (ef=256), QPS(1T) `8,111.4` / QPS(16T) `27,435.7` (ef=32), p99 `1,294.6 us` (ef=256)

## Hardware Counters (`perf stat`, `HybridV3` on `siftsmall`)
- Cycles: `10,477,520,086`, Instructions: `5,641,409,169` (IPC `0.54`)
- Cache misses: `188,939,296 / 733,500,631` (`25.76%`)
- Branch misses: `59,575,602 / 835,766,064` (`7.13%`)


## GIST1M (1,000,000 x 960D, 1,000 queries)
- **HybridV5-MT** (64-hub + RNG, M=31, efC=64): build `819.068 s`
  - `ef=32`: R@10 `0.161`, QPS(1T) `1,819.1`, QPS(16T) `5,590.3`, p50 `522.8 us`, p99 `1,116.3 us`
  - `ef=64`: R@10 `0.225`, QPS(1T) `1,230.8`, QPS(16T) `3,338.4`, p50 `786.8 us`, p99 `1,426.9 us`
  - `ef=128`: R@10 `0.312`, QPS(1T) `671.4`, QPS(16T) `2,129.6`, p50 `1,433.3 us`, p99 `3,162.5 us`
  - `ef=256`: R@10 `0.407`, QPS(1T) `435.8`, QPS(16T) `1,284.8`, p50 `2,317.5 us`, p99 `3,717.4 us`
