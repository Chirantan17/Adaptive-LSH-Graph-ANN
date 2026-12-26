import csv, os

def load_rows(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

files = [
    ("SIFT1M Baseline (V1 & hnswlib)", "results/sift1m_baseline_trace.csv"),
    ("SIFT1M HybridV3-MT", "results/sift1m_v3_mt_trace.csv"),
    ("SIFT1M HybridV4-MT", "results/sift1m_v4_mt_trace.csv"),
    ("SIFT1M HybridV5-MT", "results/sift1m_v5_mt_trace.csv"),
    ("GIST1M HybridV4-MT", "results/gist1m_v4_mt_trace.csv"),
    ("GIST1M HybridV5-MT", "results/gist1m_v5_mt_trace.csv"),
    ("SIFT1M HybridV5-MT (ef_build=200)", "results/sift1m_v5_efb200_trace.csv"),
    ("GIST1M HybridV5-MT (ef_build=128)", "results/gist1m_v5_efb128_trace.csv"),
]

os.makedirs("results", exist_ok=True)
out_path = "results/paper_tables.tex"
with open(out_path, "w") as out:
    out.write("% Auto-generated from verified benchmark CSV traces\n")
    out.write("\\begin{table}[h]\n\\centering\n\\small\n")
    out.write("\\begin{tabular}{l l r r r r r r r}\n\\hline\n")
    out.write("Dataset & Method & ef & Build (s) & R@10 & QPS (1T) & QPS (16T) & p50 (us) & p99 (us) \\\\\n\\hline\n")
    for label, p in files:
        for r in load_rows(p):
            qps_1t = float(r.get("qps") or r.get("qps_1t") or 0.0)
            qps_mt = r.get("qps_mt")
            qps_mt_str = f"{float(qps_mt):.1f}" if qps_mt else "---"
            out.write(
                f"{r['dataset']} & {r['method'].replace('_', '\\_')} & {r['ef']} & "
                f"{float(r['build_sec']):.1f} & {float(r['recall_at_10']):.4f} & "
                f"{qps_1t:.1f} & {qps_mt_str} & {float(r['p50_us']):.1f} & {float(r['p99_us']):.1f} \\\\\n"
            )
    out.write("\\hline\n\\end{tabular}\n")
    out.write("\\caption{Verified benchmark results across SIFT1M and GIST1M.}\n\\end{table}\n")
print(f"Wrote {out_path}")
