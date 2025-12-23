#export_vae_output_npz.py

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # /home/ubuntu/action_vae is home

import numpy as np
import torch
from model import ActionVAE

NPZ_IN = "/home/ubuntu/action_vae/data/hand_bimanual40.npz"
CKPT   = "/home/ubuntu/action_vae/output/both_action_vae_20251219_080928.pth"       
NPZ_OUT= "/home/ubuntu/action_vae/output/both_vae_output_19_080928.npz"

LATENT = 12
HIDDEN = (512, 256)

def main():
    d = np.load(NPZ_IN, allow_pickle=True)
    q = d["q"].astype(np.float32)                 # (N,20) raw(rad)
    t = d["t"].astype(np.int64) if "t" in d else None

    if "left_joint_names" in d and "right_joint_names" in d:
        left_joint_names  = d["left_joint_names"].astype(object)
        right_joint_names = d["right_joint_names"].astype(object)
        joint_names = np.concatenate([left_joint_names, right_joint_names]).astype(object)

    # 2) 아니면 joint_names(40) 있으면 split
    elif "joint_names" in d:
        jn = d["joint_names"].astype(object)
        assert len(jn) == q.shape[1]
        joint_names = jn
        left_joint_names  = jn[:20]
        right_joint_names = jn[20:]

    else:
        raise ValueError("No joint names in input npz")


    # joint_names = d["joint_names"] if "joint_names" in d else np.array([f"j{i}" for i in range(q.shape[1])], dtype=object)

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)

    model = ActionVAE(input_dim=q.shape[1], latent_dim=LATENT, hidden_dims=HIDDEN)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # mean/std: (1,20)
    if "mean" in ckpt and "std" in ckpt:
        mean = ckpt["mean"].astype(np.float32)
        std  = ckpt["std"].astype(np.float32)
    else:
        mean = q.mean(axis=0, keepdims=True)
        std  = q.std(axis=0, keepdims=True) + 1e-6

    q_norm = (q - mean) / std

    with torch.no_grad():
        x = torch.from_numpy(q_norm)              # (N,20)
        recon, mu, logvar = model(x)
        q_recon_norm = recon.numpy().astype(np.float32)

    # 역정규화해서 라디안으로 복원
    q_recon = q_recon_norm * std + mean

    # t가 없으면 가짜로 생성(약 90Hz 가정: 1/90.2초)
    if t is None:
        print(">> fake timestamps <<")
        dt_ns = int(1e9 / 90.2)
        t = np.arange(q_recon.shape[0], dtype=np.int64) * dt_ns

    np.savez(
        NPZ_OUT,
        t=t,
        q=q_recon.astype(np.float32),
        joint_names=joint_names,
        note="VAE reconstruction (denormalized rad)"
    )
    print("saved:", NPZ_OUT, "q:", q_recon.shape, "t:", t.shape)

if __name__ == "__main__":
    main()
