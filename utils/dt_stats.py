# 양손 데이터 입력 주기 차이 테스트

import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NPZ_PATH = "/home/ubuntu/action_vae/data/hand_bimanual40.npz"
OUT_DIR  = "/home/ubuntu/action_vae/output/dt_stats"
os.makedirs(OUT_DIR, exist_ok=True)

d = np.load(NPZ_PATH, allow_pickle=True)
dt_ns = d["pair_dt_ns"].astype(np.int64)

dt_ms = dt_ns / 1e6

print("=== pair_dt_ns stats ===")
print("N pairs:", len(dt_ms))
print("min/mean/median/max (ms):",
      float(dt_ms.min()), float(dt_ms.mean()), float(np.median(dt_ms)), float(dt_ms.max()))
print("p90/p95/p99 (ms):",
      float(np.percentile(dt_ms, 90)),
      float(np.percentile(dt_ms, 95)),
      float(np.percentile(dt_ms, 99)))

# counts under thresholds
thresholds = [10, 20, 30, 50]
print("\n=== counts with dt <= threshold ===")
for thr in thresholds:
    cnt = int((dt_ms <= thr).sum())
    ratio = 100.0 * cnt / len(dt_ms) if len(dt_ms) > 0 else 0.0
    print(f"dt <= {thr:2d} ms : {cnt:6d}  ({ratio:6.2f}%)")

# histogram (save image)
plt.figure(figsize=(10, 5))
# 보기 쉽게 0~60ms까지만 잘라서 보여주기 (원하면 숫자 바꿔도 됨)
upper = 60.0
dt_clip = dt_ms[dt_ms <= upper]

plt.hist(dt_clip, bins=120)
plt.title(f"pair dt histogram (<= {upper:.0f} ms)  N={len(dt_ms)}")
plt.xlabel("dt (ms)")
plt.ylabel("count")
plt.grid(True, alpha=0.3)

out_path = os.path.join(OUT_DIR, "pair_dt_hist_ms.png")
plt.tight_layout()
plt.savefig(out_path, dpi=250)
plt.close()

print("\nSaved histogram:", out_path)