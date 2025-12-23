import os, sys, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import argparse
import numpy as np
import torch

from model import ActionVAE

RAD2DEG = 180.0 / np.pi


def ckpt_tail6(ckpt_name_or_path: str) -> str:
    base = os.path.basename(ckpt_name_or_path)
    stem = os.path.splitext(base)[0]  # .pth 제거
    m = re.search(r'(\d{6})(?!.*\d)', stem)  # 마지막 6자리 숫자
    return m.group(1) if m else stem[-6:]

def load_ckpt(path: str):
    # torch 2.6+ 호환
    try:
        ckpt = torch.load(path, map_location="cpu")
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt

def get_state_dict(ckpt):
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt  # state_dict만 저장된 경우

def as_row(vals, widths):
    out = []
    for v, w in zip(vals, widths):
        s = str(v)
        out.append(s[:w].ljust(w))
    return " | ".join(out)

@torch.no_grad()
def eval_model(ckpt_path: str, data_npz: str, noise_stds, batch=2048, hidden1=128, hidden2=64,
               use_minmax_violation=True, minmax_pad_deg=0.0, outlier_degs=(10.0,), max_samples=0):

    ckpt = load_ckpt(ckpt_path)

    # --- load data ---
    d = np.load(data_npz, allow_pickle=True)
    q = d["q"].astype(np.float32)  # (N,J) rad
    N, J = q.shape
    if max_samples and max_samples > 0:
        N = min(N, max_samples)
        q = q[:N]

    # 데이터 기반 "범위 밖" 판정용 min/max
    q_min = q.min(axis=0)  # rad
    q_max = q.max(axis=0)  # rad
    pad_rad = (minmax_pad_deg / RAD2DEG)

    # --- norm (ckpt에 저장된 mean/std 우선) ---
    if isinstance(ckpt, dict) and "mean" in ckpt and "std" in ckpt:
        mean = np.array(ckpt["mean"], dtype=np.float32)
        std  = np.array(ckpt["std"], dtype=np.float32)
        # shape 안전장치
        mean = mean.reshape(1, -1) if mean.ndim == 1 else mean
        std  = std.reshape(1, -1) if std.ndim == 1 else std
    else:
        mean = q.mean(axis=0, keepdims=True)
        std  = q.std(axis=0, keepdims=True) + 1e-6

    qn = (q - mean) / (std + 1e-6)  # normalized input

    # --- model config ---
    latent_dim = int(ckpt.get("latent_dim", 4)) if isinstance(ckpt, dict) else 4
    input_dim  = int(ckpt.get("input_dim", J)) if isinstance(ckpt, dict) else J

    model = ActionVAE(input_dim=input_dim, latent_dim=latent_dim, hidden_dims=(hidden1, hidden2))
    model.load_state_dict(get_state_dict(ckpt), strict=True)
    model.eval()

    # --- collect mu for all samples (batched) ---
    mus = []
    for s in range(0, N, batch):
        x = torch.from_numpy(qn[s:s+batch])
        mu, logvar = model.encode(x)
        mus.append(mu.cpu().numpy())
    mu_all = np.concatenate(mus, axis=0).astype(np.float32)  # (N,Z)

    results = []
    for ns in noise_stds:
        # noise on z (mu + ns * eps)
        eps = np.random.randn(*mu_all.shape).astype(np.float32)
        z = mu_all + (ns * eps)

        # decode batched
        recon_list = []
        for s in range(0, N, batch):
            zt = torch.from_numpy(z[s:s+batch])
            xn = model.decode(zt).cpu().numpy().astype(np.float32)  # normalized recon
            xr = xn * std + mean  # rad
            recon_list.append(xr)
        recon = np.concatenate(recon_list, axis=0)  # (N,J) rad

        diff = recon - q
        rmse_rad = float(np.sqrt((diff**2).mean()))
        mae_rad  = float(np.abs(diff).mean())
        rmse_deg = rmse_rad * RAD2DEG
        mae_deg  = mae_rad * RAD2DEG

        max_abs_deg = float(np.abs(diff).max() * RAD2DEG)

        # # outlier rate (|err| > outlier_deg)
        # outlier_rate = float((np.abs(diff) * RAD2DEG > outlier_deg).mean() * 100.0)

        abs_err_deg = np.abs(diff) * RAD2DEG

        # 여러 임계값에 대한 outlier 비율(원소 기준: N*J 중 초과 비율)
        outlier_rates = {
            float(th): float((abs_err_deg > th).mean() * 100.0)
            for th in outlier_degs
        }

        # min/max violation rate (decoded pose goes outside data range)
        if use_minmax_violation:
            viol = (recon < (q_min - pad_rad)) | (recon > (q_max + pad_rad))
            viol_rate = float(viol.any(axis=1).mean() * 100.0)  # % of frames with any joint out of range
        else:
            viol_rate = float("nan")

        results.append({
            "noise_std": ns,
            "rmse_deg": rmse_deg,
            "mae_deg": mae_deg,
            "max_abs_deg": max_abs_deg,
            "outliers": outlier_rates,
            "range_violation_%": viol_rate,
        })

    meta = {
        "ckpt": os.path.basename(ckpt_path),
        "latent_dim": latent_dim,
        "N": N,
    }
    return meta, results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", default="/home/ubuntu/action_vae/data/hand_right20.npz")
    ap.add_argument("--ckpts", nargs="+", required=True, help="비교할 체크포인트 경로들 (여러 개 가능)")
    ap.add_argument("--noise_stds", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--hidden1", type=int, default=512)
    ap.add_argument("--hidden2", type=int, default=256)
    ap.add_argument("--outlier_degs", nargs="+", type=float, default=[10.0], help="outlier threshold(s) in degrees, e.g. 10 20 30")
    ap.add_argument("--minmax_pad_deg", type=float, default=0.0, help="데이터 min/max 범위에 여유(도)")
    ap.add_argument("--max_samples", type=int, default=0, help="0이면 전체 사용, 아니면 앞에서부터 N개만")
    args = ap.parse_args()

    ### ---- pretty print ---- ###

    base_widths = [6, 6, 6, 10, 10, 10]
    out_w = 10
    widths = base_widths + [out_w] * len(args.outlier_degs)

    header = ["ckpt", "z", "noise", "RMSE(dg)", "MAE(dg)", "Max"] + \
             [f"> {th:g}°(%)" for th in args.outlier_degs]

    print(as_row(header, widths))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    for ckpt_path in args.ckpts:
        meta, rows = eval_model(
            ckpt_path=ckpt_path,
            data_npz=args.data_npz,
            noise_stds=args.noise_stds,
            batch=args.batch,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            outlier_degs=tuple(args.outlier_degs),
            minmax_pad_deg=args.minmax_pad_deg,
            max_samples=args.max_samples,
        )

        for r in rows:
            vals = [
                ckpt_tail6(meta["ckpt"]),
                meta["latent_dim"],
                f'{r["noise_std"]:.2f}',
                f'{r["rmse_deg"]:.4f}',
                f'{r["mae_deg"]:.4f}',
                f'{r["max_abs_deg"]:.3f}',
            ]
            vals += [f'{r["outliers"][th]:.3f}' for th in args.outlier_degs]
            print(as_row(vals, widths))


        # 범위 밖(데이터 min/max 밖)도 같이 보고 싶으면 아래 줄 주석 해제해서 출력
        # print("  range_violation(%):", [(rr["noise_std"], rr["range_violation_%"]) for rr in rows])

if __name__ == "__main__":
    main()


"""
python /home/ubuntu/action_vae/utils/noise_robustness.py \
  --data_npz /home/ubuntu/action_vae/data/hand_bimanual40.npz \
  --ckpts /home/ubuntu/action_vae/output/both_action_vae_20251219_074101.pth \
  --noise_stds 0 0.05 0.10 0.20 \
  --outlier_degs 10 20 30 \
  --batch 256

"""