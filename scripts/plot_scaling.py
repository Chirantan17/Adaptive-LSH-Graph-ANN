import csv, os
import matplotlib.pyplot as plt
import numpy as np

files = [
    ("HybridV3-MT", "results/sift1m_v3_mt_trace.csv"),
    ("HybridV4-MT", "results/sift1m_v4_mt_trace.csv"),
    ("HybridV5-MT", "results/sift1m_v5_mt_trace.csv"),
    ("HybridV5-MT (efb=200)", "results/sift1m_v5_efb200_trace.csv"),
]

labels, q1, q16 = [], [], []
for name, p in files:
    if not os.path.exists(p):
        continue
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["ef"]) == 32:
                labels.append(name)
                q1.append(float(r["qps_1t"]))
                q16.append(float(r["qps_mt"]))

x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(7.2, 4.4))
b1 = ax.bar(x - w/2, q1, w, label="1 Thread (1T)")
b2 = ax.bar(x + w/2, q16, w, label="16 Threads (16T)")
ax.set_title("SIFT1M (1M x 128D, ef=32): 1T vs 16T QPS Scaling")
ax.set_ylabel("Queries Per Second (QPS)")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.grid(axis="y", alpha=0.3); ax.legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 400, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5)

os.makedirs("figures", exist_ok=True)
out = "figures/sift1m_1t_vs_16t_scaling.png"
plt.tight_layout(); plt.savefig(out, dpi=200)
print(f"Saved {out}")
