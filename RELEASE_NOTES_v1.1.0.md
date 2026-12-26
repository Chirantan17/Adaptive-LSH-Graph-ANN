# Adaptive-LSH-Graph-ANN v1.1.0

Release focused on reproducible `ef_build` ablations on SIFT1M and GIST1M, explicit WSL2 `perf stat` hardware-counter documentation, clean two-column LaTeX tables, and citation metadata.

## Highlights
- **SIFT1M (`HybridV5-MT`, `M=31`, 64 hubs, `ef_build=200`, `ef_search=32..512`):**
  - Build time: `331.455 s` (vs. `hnswlib` `M=16, efC=200`: `515.0 s`).
  - Recall@10: `0.6389` (`ef=32`), `0.7232` (`64`), `0.7924` (`128`), `0.8457` (`256`), `0.8855` (`512`).
  - QPS (1T / 16T): `7,279.3` / `27,113.9` (`ef=32`), `1,380.5` / `6,943.9` (`ef=256`).
  - Latency p99 at `ef=256`: `1,376.6 ?s` (vs. `hnswlib`: `1,574.8 ?s`).
- **End-to-End WSL2 `perf stat` (SIFT1M build + multi-`ef` search):**
  - `14,761,942,457,775` `cycles:u`, `2,275,421,446,148` `instructions:u` (~`0.154` IPC), `158,683,120,441` `L1-dcache-load-misses:u` (`391.99 s` elapsed).
  - Note: `LLC-load-misses:u` reports `<not supported>` under WSL2.
- **GIST1M (`HybridV5-MT`, `M=31`, 64 hubs, `ef_build=128`, `ef_search=32..512`):**
  - Build time: `1,495.849 s`.
  - Recall@10: `0.2830` (`ef=32`), `0.3681` (`64`), `0.4636` (`128`), `0.5634` (`256`), `0.6629` (`512`).
  - QPS (1T / 16T): `2,155.8` / `6,505.9` (`ef=32`), `467.6` / `1,253.9` (`ef=256`), `252.2` / `744.2` (`ef=512`).
  - Latency p99 at `ef=256`: `3,021.3 ?s`.
- **Reproducibility & Paper Hygiene:**
  - Updated `scripts/verify_all.sh` (12 artifacts), `scripts/export_latex_tables.py`, `scripts/plot_all.py`, and `scripts/plot_scaling.py`.
  - Fixed `results/paper_tables.tex` scaling (`\columnwidth`) so `paper/paper_outline.pdf` compiles with zero errors and zero `Overfull \hbox` warnings.
  - Fixed `CITATION.cff` YAML indentation and bumped version to `1.1.0`.
  - Regenerated `figures/sift1m_comparison.png` and `figures/sift1m_1t_vs_16t_scaling.png`.
