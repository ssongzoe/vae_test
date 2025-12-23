
import os, re
import numpy as np
import matplotlib.pyplot as plt

orig_path="/home/ubuntu/action_vae/data/hand_bimanual40.npz"
reco_path="/home/ubuntu/action_vae/output/both_vae_output_19_080928.npz"

base = os.path.basename(reco_path)  
m = re.search(r"(\d{6})(?=\.npz$)", base)
tag = m.group(1) if m else "noid"

out_dir="/home/ubuntu/action_vae/output/plots"
os.makedirs(out_dir, exist_ok=True)

orig_npz = np.load(orig_path, allow_pickle=True)
reco_npz = np.load(reco_path, allow_pickle=True)

orig = orig_npz["q"].astype(np.float32)
reco = reco_npz["q"].astype(np.float32)

n = min(len(orig), len(reco))
orig = orig[:n]
reco = reco[:n]

RAD2DEG = 180.0 / np.pi

diff = reco - orig  # (N, 20)

# joint names 있으면 라벨로
joint_names = orig_npz["joint_names"] if "joint_names" in orig_npz else np.array([f"j{i}" for i in range(diff.shape[1])], dtype=object)
joint_names = [str(x) for x in joint_names]

rmse_rad = np.sqrt((diff**2).mean(axis=0))
mae_rad  = np.abs(diff).mean(axis=0)
max_abs_rad = np.abs(diff).max()

rmse_deg = rmse_rad * RAD2DEG
mae_deg  = mae_rad  * RAD2DEG
max_abs_deg = max_abs_rad * RAD2DEG

print("=== VAE Reconstruction Error Analysis ===")
print("output npz:", reco_path)
print("N:", n)

print("\n[RMSE]")
print("  mean: rad=", float(rmse_rad.mean()), " deg=", float(rmse_deg.mean()))
print("  max : rad=", float(rmse_rad.max()),  " deg=", float(rmse_deg.max()))

print("\n[MAE]")
print("  mean: rad=", float(mae_rad.mean()),  " deg=", float(mae_deg.mean()))
print("  max : rad=", float(mae_rad.max()),   " deg=", float(mae_deg.max()))

print("\n[MAX |error| overall]")
print("  rad=", float(max_abs_rad), " deg=", float(max_abs_deg))


# # 관절별 |오차| 분포 박스플롯 - 단위: 도 (표본이 너무 많으면 다운샘플)
# step = max(1, n // 5000)  # 약 5천 샘플만 사용
# abs_err_ds_deg = np.abs(diff[::step, :]) * RAD2DEG

# plt.figure(figsize=(16,4))
# plt.boxplot([abs_err_ds_deg[:, j] for j in range(abs_err_ds_deg.shape[1])], showfliers=False)
# plt.title(f"Per-joint |error| distribution (boxplot, downsample step={step}, fliers hidden)")
# plt.xlabel("Joint")
# plt.ylabel("|error| (degrees)")
# plt.xticks(np.arange(1, diff.shape[1] + 1), joint_names, rotation=45, ha="right")
# p1 = os.path.join(out_dir, f"abs_error_boxplot_per_joint_{tag}.png")
# plt.tight_layout()
# plt.savefig(p1, dpi=200)
# plt.close()
# print("saved:", p1)


# 여기서 보고 싶은 관절 선택 (기본: 1번)
joint_idx = 7
joint_name = joint_names[joint_idx] if joint_idx < len(joint_names) else f"j{joint_idx}"

start_idx = 0
end_idx = 1000
orig_deg = orig[start_idx:end_idx, joint_idx] * RAD2DEG
reco_deg = reco[start_idx:end_idx, joint_idx] * RAD2DEG
err_deg  = (reco[start_idx:end_idx, joint_idx] - orig[start_idx:end_idx, joint_idx]) * RAD2DEG


t = np.arange(end_idx)

# Taller figure + thinner lines (TOP only)
fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))

lw = 1.0  # thinner line

# auto y-zoom with padding
ymin = min(orig_deg.min(), reco_deg.min())
ymax = max(orig_deg.max(), reco_deg.max())
pad = 0.10 * (ymax - ymin + 1e-6)

ax1.plot(t, orig_deg, label="Input (orig)", linewidth=lw)
ax1.plot(t, reco_deg, label="Output (recon)", linewidth=lw)
ax1.set_title(f"Single-joint time series (first {end_idx} samples) - {joint_name}")
ax1.set_xlabel("Sample index")
ax1.set_ylabel("Angle (deg)")
ax1.set_ylim(ymin - pad, ymax + pad)
ax1.legend(loc="best")
ax1.grid(True, alpha=0.3)

plt.tight_layout()
save_path = os.path.join(out_dir, f"{joint_name}_first200_19_{tag}.png")
plt.savefig(save_path, dpi=250)
plt.close()

print("Saved:", save_path)