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
### WSL2 `perf stat` Capability Note
- Supported hardware counters in WSL2 Ubuntu: `cycles:u`, `instructions:u`, `L1-dcache-load-misses:u`.
- Unsupported counter in WSL2: `LLC-load-misses:u` (`<not supported>`).
- Raw ablation trace saved to `results/sift1m_v5_efb200_perf.log`.
### SIFT1M `HybridV5-MT` (`ef_build=200`, `M=31`, 64 hubs) + End-to-End `perf stat`
- Build time: `331.455 s` (vs. `hnswlib` `efC=200`: `515.0 s`)
- `ef=32`: R@10 `0.639`, QPS(1T) `7,279.3`, QPS(16T) `27,113.9`, p50 `129.5 ?s`, p99 `274.3 ?s`
- `ef=64`: R@10 `0.723`, QPS(1T) `4,947.9`, QPS(16T) `15,076.1`, p50 `197.5 ?s`, p99 `390.1 ?s`
- `ef=128`: R@10 `0.792`, QPS(1T) `2,558.8`, QPS(16T) `10,417.9`, p50 `368.0 ?s`, p99 `768.4 ?s`
- `ef=256`: R@10 `0.846`, QPS(1T) `1,380.5`, QPS(16T) `6,943.9`, p50 `703.3 ?s`, p99 `1,376.6 ?s`
- `ef=512`: R@10 `0.886`, QPS(1T) `751.2`, QPS(16T) `4,282.7`, p50 `1,291.0 ?s`, p99 `2,633.4 ?s`
- End-to-end `perf stat` (build + multi-ef search, WSL2): `14,761,942,457,775` `cycles:u`, `2,275,421,446,148` `instructions:u` (IPC ? `0.154`), `158,683,120,441` `L1-dcache-load-misses:u` (`391.99 s` elapsed, `5,267.42 s` user, `27.03 s` sys; `LLC-load-misses:u` unsupported in WSL2).
### GIST1M `HybridV5-MT` (`ef_build=128`, `M=31`, 64 hubs)
- Build time: `1,495.849 s`
- `ef=32`: R@10 `0.2830`, QPS(1T) `2,155.8`, QPS(16T) `6,505.9`, p50 `435.4 ?s`, p99 `883.2 ?s`
- `ef=64`: R@10 `0.3681`, QPS(1T) `1,421.6`, QPS(16T) `3,669.1`, p50 `702.3 ?s`, p99 `1,136.6 ?s`
- `ef=128`: R@10 `0.4636`, QPS(1T) `795.6`, QPS(16T) `1,982.8`, p50 `1,266.0 ?s`, p99 `2,091.9 ?s`
- `ef=256`: R@10 `0.5634`, QPS(1T) `467.6`, QPS(16T) `1,253.9`, p50 `2,181.4 ?s`, p99 `3,021.3 ?s`
- `ef=512`: R@10 `0.6629`, QPS(1T) `252.2`, QPS(16T) `744.2`, p50 `4,033.7 ?s`, p99 `6,761.0 ?s`
