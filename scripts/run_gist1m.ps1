# Run after Terminal-1 finishes SIFT1M HybridV4-MT
$ErrorActionPreference = "Stop"
Set-Location "D:\2.MyProjects\hybrid_ann_engine"
Write-Host "=== RUNNING HYBRID V4-MT ON GIST1M (1,000,000 x 960D) ===" -ForegroundColor Cyan
wsl bash -lc "cd /mnt/d/2.MyProjects/hybrid_ann_engine && ./build_wsl/bench_hybrid_v4_mt data/gist gist results/gist1m_v4_mt_trace.csv 64 2"
python scripts/plot_all.py gist1m results/gist1m_v4_mt_trace.csv
python scripts/export_latex_tables.py
Write-Host "=== GIST1M V4-MT & LATEX TABLES COMPLETE ===" -ForegroundColor Green
