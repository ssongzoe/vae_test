import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)  

import argparse
import numpy as np
import torch

from model import ActionVAE



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_npz", default="/home/ubuntu/action_vae/data/hand_bimanual40.npz")
    ap.add_argument("--ckpt", default="/home/ubuntu/action_vae/output/both_action_vae_20251219_080152.pth")
    ap.add_argument("--latent_dim", type=int, default=12)
    ap.add_argument("--hidden1", type=int, default=512)
    ap.add_argument("--hidden2", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--active_thr", type=float, default=1e-2, help="var(mu_k) threshold")
    args = ap.parse_args()

    # ----- load data -----
    d = np.load(args.data_npz, allow_pickle=True)
    q = d["q"].astype(np.float32)  # (N,20) rad
    N, J = q.shape

    mean = q.mean(axis=0, keepdims=True)
    std  = q.std(axis=0, keepdims=True) + 1e-6

    qn = (q - mean) / (std + 1e-6)

    # ----- model -----
    model = ActionVAE(input_dim=J, latent_dim=args.latent_dim, hidden_dims=(args.hidden1, args.hidden2))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model.load_state_dict(state_dict)
    model.eval()

    print(f"Loaded model from {args.ckpt}")

    # ----- extract mu/logvar in batches -----
    mus = []
    logvars = []
    with torch.no_grad():
        for s in range(0, N, args.batch):
            x = torch.from_numpy(qn[s:s+args.batch])  # (B,J)
            mu, logvar = model.encode(x)
            mus.append(mu.cpu().numpy())
            logvars.append(logvar.cpu().numpy())

    mu = np.concatenate(mus, axis=0)        # (N,Z)
    logvar = np.concatenate(logvars, axis=0)# (N,Z)

    # ----- stats -----
    mu_mean = mu.mean(axis=0)
    mu_var  = mu.var(axis=0)   # population var
    mu_std  = np.sqrt(mu_var + 1e-12)

    # q(z|x) 평균 분산(= E[sigma^2])도 같이 보면 좋음
    sigma2_mean = np.exp(logvar).mean(axis=0)

    active = mu_var > args.active_thr
    num_active = int(active.sum())

    print("=== Latent mu stats ===")
    for k in range(args.latent_dim):
        print(f"dim {k}: mean={mu_mean[k]: .4f}  std={mu_std[k]: .4f}  var={mu_var[k]: .4f}  E[sigma^2]={sigma2_mean[k]: .4f}  active={bool(active[k])}")

    print("\n=== Summary ===")
    print(f"N={N}  latent_dim={args.latent_dim}")
    print(f"active_thr={args.active_thr}  active_units={num_active}/{args.latent_dim}")
    print(f"mu_mean_abs_avg={np.mean(np.abs(mu_mean)):.4f}")
    print(f"mu_var_avg={mu_var.mean():.4f}  mu_var_min={mu_var.min():.4f}  mu_var_max={mu_var.max():.4f}")

if __name__ == "__main__":
    main()
