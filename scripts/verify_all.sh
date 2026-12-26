#!/usr/bin/env bash
set -euo pipefail
echo '=== [1/3] Configuring & building C++20 targets ==='
cmake -S . -B build_wsl -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_wsl -j
echo '=== [2/3] Checking benchmark traces & figures ==='
for f in results/sift1m_baseline_trace.csv results/sift1m_v3_mt_trace.csv results/sift1m_v4_mt_trace.csv results/sift1m_v5_mt_trace.csv results/gist1m_v5_mt_trace.csv results/sift1m_v5_efb200_trace.csv results/gist1m_v5_efb128_trace.csv results/sift1m_v5_efb200_perf.log results/paper_tables.tex figures/sift1m_comparison.png figures/sift1m_1t_vs_16t_scaling.png figures/gist1m_comparison.png; do
  if [[ -f "$f" ]]; then echo "  [OK] $f"; else echo "  [MISSING] $f"; fi
done
echo '=== [3/3] Verification complete ==='
