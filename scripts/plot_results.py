import csv, sys, os
from collections import defaultdict

csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/sift1m_baseline_trace.csv"
out_png = sys.argv[2] if len(sys.argv) > 2 else "figures/sift1m_recall_qps.png"

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; run: pip install matplotlib")
    sys.exit(0)

series = defaultdict(list)
with open(csv_path, newline="") as f:
    for row in csv.DictReader(f):
        series[row["method"]].append((
            float(row["recall_at_10"]),
            float(row["qps"]),
            float(row["p50_us"]),
            float(row["p99_us"]),
            int(row["ef"]),
        ))

os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

for method, pts in series.items():
    pts.sort(key=lambda x: x[0])
    rec = [p[0] for p in pts]
    qps = [p[1] for p in pts]
    p99 = [p[3] for p in pts]
    ax1.plot(rec, qps, marker="o", label=method)
    ax2.plot(rec, p99, marker="s", label=method)

ax1.set_title("Recall@10 vs QPS (Higher is Better)")
ax1.set_xlabel("Recall@10")
ax1.set_ylabel("QPS")
ax1.set_yscale("log")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.set_title("Recall@10 vs p99 Latency (Lower is Better)")
ax2.set_xlabel("Recall@10")
ax2.set_ylabel("p99 Latency (us)")
ax2.set_yscale("log")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig(out_png, dpi=180)
print(f"Saved plot to {out_png}")
