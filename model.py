import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# from torch.utils.data import Dataset, DataLoader
# from dataloader import LeRobotActionDataset


class ActionVAE(nn.Module):
    def __init__(self, input_dim=20, latent_dim=4, hidden_dims=(128, 64)):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        h1, h2 = hidden_dims

        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        self.fc3 = nn.Linear(latent_dim, h2)
        self.fc4 = nn.Linear(h2, h1)
        self.fc_out = nn.Linear(h1, input_dim)

    def encode(self, x):
        # x: (B, 20)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # z = mu + sigma * epsilon
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc3(z))
        h = F.relu(self.fc4(h))
        x_recon = self.fc_out(h)
        return x_recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

    def get_latent(self, x):
        self.eval()
        with torch.no_grad():
            mu, logvar = self.encode(x)
        return mu


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    # recon_x, x shape: (B, 20)
    # Reconstruction loss: MSE (연속 action)
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')

    # KL divergence: 0.5 * Σ(μ^2 + σ^2 - logσ^2 - 1)
    # logvar = log(σ^2)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def load_model_eval():
    model = ActionVAE(input_dim=20, latent_dim=4, hidden_dims=(128, 64)).to(device)

    checkpoint = torch.load("action_vae.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()
    print("Model loaded for inference.")


def load_model():
    load_path = "action_vae.pth"

    model = ActionVAE(input_dim=20, latent_dim=4, hidden_dims=(128, 64)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    checkpoint = torch.load(load_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    print(f"Loaded model from {load_path}, resume from epoch {start_epoch}")


if __name__ == "__main__":
    parquet_dir = '/home/ubuntu/action_vae/Pick_pasta_2/data/chunk-000'
    torch_dataset = LeRobotActionDataset(parquet_dir)
    loader = DataLoader(torch_dataset, batch_size=128, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ActionVAE(input_dim=20, latent_dim=4, hidden_dims=(128, 64)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 50
    beta = 1.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for batch in loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            recon_batch, mu, logvar = model(batch)
            loss, recon_loss, kl_loss = vae_loss(recon_batch, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.size(0)
            total_recon += recon_loss.item() * batch.size(0)
            total_kl += kl_loss.item() * batch.size(0)

        avg_loss = total_loss / len(torch_dataset)
        avg_recon = total_recon / len(torch_dataset)
        avg_kl = total_kl / len(torch_dataset)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
            f"Loss: {avg_loss:.4f} Recon: {avg_recon:.4f} KL: {avg_kl:.4f}")



    save_path = "action_vae.pth"

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
    }, save_path)

    print(f"Saved model to {save_path}")








