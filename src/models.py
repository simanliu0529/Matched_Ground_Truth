"""LSTM autoencoder and optional classifier head hook."""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAE(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        hidden_size: int = 64,
        latent_dim: int = 32,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_size, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.to_output = nn.Linear(hidden_size, input_dim)

    def _last_valid_hidden(
        self, output: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        # output: (B, T, H)
        if mask is None:
            return output[:, -1, :]
        lengths = mask.sum(dim=1).clamp(min=1).long()  # (B,)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
        return output.gather(1, idx).squeeze(1)

    def encode(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # zero-out padded steps so they don't dominate
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        out, _ = self.encoder(x)
        h = self._last_valid_hidden(out, mask)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        h0 = self.from_latent(z)  # (B, H)
        dec_in = h0.unsqueeze(1).expand(-1, seq_len, -1).contiguous()
        out, _ = self.decoder(dec_in)
        return self.to_output(out)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, mask)
        recon = self.decode(z, x.size(1))
        return recon, z


class ClassifierHead(nn.Module):
    """Reserved for future supervised training; not used by default."""

    def __init__(self, latent_dim: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, n_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def masked_mse(
    recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    if mask is None:
        return nn.functional.mse_loss(recon, target)
    m = mask.unsqueeze(-1)
    denom = m.sum() * recon.size(-1)
    denom = torch.clamp(denom, min=1.0)
    return ((recon - target).pow(2) * m).sum() / denom
