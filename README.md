# Hybrid ANN Engine (C++20 / AVX2 / OpenMP)

High-performance single-layer proximity graph engine with cache-line-aligned nodes (`alignas(64)`), AVX2/FMA L2 distance kernels, RNG-style diversity pruning, and OpenMP-parallel construction and query execution.

## Build (WSL2 Ubuntu)
```bash
cmake -S . -B build_wsl -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_wsl -j
```

## Benchmarks
- **SIFT10K (`siftsmall`):** `./build_wsl/bench_hybrid_v3 data/siftsmall siftsmall results/siftsmall_v3_trace.csv 4`
- **SIFT1M (1M x 128D):** `./build_wsl/bench_hybrid_v5_mt data/sift sift results/sift1m_v5_mt_trace.csv 128`
- **GIST1M (1M x 960D):** `./scripts/run_gist1m.ps1`

## Plotting & LaTeX Export
```bash
python scripts/plot_all.py sift1m results/sift1m_baseline_trace.csv results/sift1m_v3_mt_trace.csv results/sift1m_v4_mt_trace.csv results/sift1m_v5_mt_trace.csv
python scripts/export_latex_tables.py
```

See `EXPERIMENT_LOG.md` for verified numbers and `results/paper_tables.tex` for auto-generated LaTeX tables.
