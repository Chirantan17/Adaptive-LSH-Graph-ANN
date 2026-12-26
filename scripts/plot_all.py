import csv, os, sys
from collections import defaultdict
import matplotlib.pyplot as plt

dataset = sys.argv[1] if len(sys.argv) > 1 else "sift1m"
csv_files = sys.argv[2:] if len(sys.argv) > 2 else [
    "results/sift1m_baseline_trace.csv",
    "results/sift1m_v3_mt_trace.csv",
    "results/sift1m_v4_mt_trace.csv",
    "results/sift1m_v5_mt_trace.csv",
    "results/sift1m_v5_efb200_trace.csv",
]

series = defaultdict(list)
for p in csv_files:
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        print(f"Skipping missing/empty: {p}")
        continue
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            qps_val = float(r.get("qps") or r.get("qps_1t") or 0.0)
            series[r["method"]].append((
                float(r["recall_at_10"]),
                qps_val,
                float(r["p50_us"]),
                float(r["p99_us"]),
                float(r["build_sec"]),
            ))

if not series:
    print("No data loaded.")
    sys.exit(0)

os.makedirs("figures", exist_ok=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
for method, pts in series.items():
    pts.sort(key=lambda x: x[0])
    rec = [x[0] for x in pts]
    qps = [x[1] for x in pts]
    p99 = [x[3] for x in pts]
    bsec = pts[0][4]
    label = f"{method} (build {bsec:.1f}s)"
    ax1.plot(rec, qps, marker="o", linewidth=2, label=label)
    ax2.plot(rec, p99, marker="s", linewidth=2, label=label)

ax1.set_title(f"{dataset.upper()}: Recall@10 vs 1T QPS (Higher is Better)")
ax1.set_xlabel("Recall@10"); ax1.set_ylabel("QPS (1T)"); ax1.set_yscale("log"); ax1.grid(True, alpha=0.3); ax1.legend()

ax2.set_title(f"{dataset.upper()}: Recall@10 vs p99 Latency (Lower is Better)")
ax2.set_xlabel("Recall@10"); ax2.set_ylabel("p99 Latency (us)"); ax2.set_yscale("log"); ax2.grid(True, alpha=0.3); ax2.legend()

out_png = f"figures/{dataset}_comparison.png"
plt.tight_layout()
plt.savefig(out_png, dpi=200)
print(f"Saved {out_png}")
