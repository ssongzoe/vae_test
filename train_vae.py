# train_right_vae.py
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from model import ActionVAE, vae_loss
from dataloader_npz import NPZJointDataset
from datetime import datetime

def main():

    # npz_path = "/home/ubuntu/action_vae/data/hand_right20.npz"
    npz_path = "/home/ubuntu/action_vae/data/hand_bimanual40.npz"
    ds = NPZJointDataset(npz_path, key="q", normalize=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = f"/home/ubuntu/action_vae/output/both_action_vae_{ts}.pth"

    n_val = max(1, int(0.1 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0, drop_last=True)
    vloader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    num_epochs = 1500
    beta = 1e-2 # KL weight
    best_val = 1e18
    lr = 1e-3
    patience = 50
    bad_epochs = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = ActionVAE(input_dim=40, latent_dim=12,hidden_dims=(512, 256)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, num_epochs + 1):
        model.train()
        tr_loss = tr_rec = tr_kl = 0.0
        for batch in loader:
            batch = batch.to(device)

            opt.zero_grad(set_to_none=True)
            recon, mu, logvar = model(batch)
            loss, rec, kl = vae_loss(recon, batch, mu, logvar, beta=beta)
            loss.backward()
            opt.step()

            tr_loss += loss.item()
            tr_rec += rec.item()
            tr_kl += kl.item()

        tr_loss /= len(loader); tr_rec /= len(loader); tr_kl /= len(loader)

        model.eval()
        va_loss = va_rec = va_kl = 0.0
        with torch.no_grad():
            for batch in vloader:
                batch = batch.to(device)
                recon, mu, logvar = model(batch)
                loss, rec, kl = vae_loss(recon, batch, mu, logvar, beta=beta)
                va_loss += loss.item()
                va_rec += rec.item()
                va_kl += kl.item()

        va_loss /= len(vloader); va_rec /= len(vloader); va_kl /= len(vloader)

        print(f"[ep {ep:03d}] train loss={tr_loss:.4f} rec={tr_rec:.4f} kl={tr_kl:.4f} | val loss={va_loss:.4f} rec={va_rec:.4f} kl={va_kl:.4f}")

        if va_loss >= best_val:
            bad_epochs += 1
            if bad_epochs == patience:
                print("Early stopping triggered.")
                break

        if va_loss < best_val:
            best_val = va_loss
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "mean": ds.mean,
                "std": ds.std,
                "epoch": ep,
                "beta": beta,
                "latent_dim": model.latent_dim,
                "input_dim": model.input_dim,
               "joint_names": ds.joint_names,
            }, ckpt_path)


    print(f"Saved best to {ckpt_path}")

if __name__ == "__main__":
    main()
