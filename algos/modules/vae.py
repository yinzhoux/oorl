"""
VAE with beta.
"""

from multiprocessing import reduction
import torch
from torch import nn
from typing import Sequence, Tuple
from network_utils import make_mlp


class VAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int],
        lr: float = 1e-5,
        beta: float = 1.0,
    ):
        super().__init__()

        self.lr = lr
        self.beta = beta
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.encoder = make_mlp([input_dim, *hidden_dims, 2 * latent_dim])
        self.decoder = make_mlp([latent_dim, *hidden_dims, input_dim])

        self.optimizer = torch.optim.AdamW(
            params=[
                {"params": self.encoder.parameters(), "lr": self.lr},
                {"params": self.decoder.parameters(), "lr": self.lr},
            ]
        )

    def encode(self, input):
        output = self.encoder(input)
        return (
            output[:, : self.latent_dim],
            output[:, self.latent_dim :],
        )  # mu, 2 * log_std

    def decode(self, input):
        return self.decode(input)

    def reconstruction_loss(self, input, recons):
        return (
            torch.nn.functional.mse_loss(input, recons, reduce="sum") / input.shape[0]
        )

    def kl_loss(self, mu, log_std):
        return -0.5 * torch.sum(1 + log_std - mu**2 - torch.exp(log_std)) / mu.shape[0]

    def loss(self, input):
        mu, log_std = self.encode(input)
        latent_dist = torch.distributions.Normal(mu, 0.5 * torch.exp(log_std))
        latent = latent_dist.rsample()
        recons = self.decode(latent)

        recon_loss = self.reconstruction_loss(input)
        kl_loss = self.kl_loss(input)

        loss = recon_loss + self.beta * kl_loss
        return loss, {
            "reconstruction_loss": recon_loss.detach().item(),
            "kl_loss": kl_loss.detach().item(),
            "loss": loss.detach().item(),
        }

    def update(self, input):
        loss, infos = self.loss(input)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return infos


class ConditionalVAE(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int],
        beta: float = 1.0,
    ):
        super().__init__()

        self.beta = beta
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.encoder = make_mlp(
            [cond_dim + input_dim, *hidden_dims, 2 * latent_dim], nn.GELU
        )
        self.decoder = make_mlp(
            [cond_dim + latent_dim, *hidden_dims, input_dim], nn.GELU
        )

    def encode(self, condition, input):
        output = self.encoder(torch.cat([condition, input], dim=-1))
        return output[:, : self.latent_dim], output[:, self.latent_dim :]  # mu, log_std

    def decode(self, condition, latent):
        return self.decoder(torch.cat([condition, latent], dim=-1))

    def reconstruction_loss(self, input, recons):
        return (
            torch.nn.functional.mse_loss(input, recons, reduction="sum")
            / input.shape[0]
        )

    def kl_loss(self, mu, log_std):
        return (
            -0.5
            * torch.sum(
                1
                + 2 * log_std
                - mu**2
                - torch.exp(2 * log_std)  # 1 + 2 * \sigma - mu ^ 2 - \sigma ^ 2
            )
            / mu.shape[0]
        )

    def loss(self, condition, input):
        mu, log_std = self.encode(condition, input)
        log_std = torch.clamp(log_std, -4, 15)
        latent_dist = torch.distributions.Normal(mu, log_std.exp())
        latent = latent_dist.rsample()
        recons = self.decode(condition, latent)

        recon_loss = self.reconstruction_loss(input, recons)
        kl_loss = self.kl_loss(mu, log_std)

        loss = recon_loss + self.beta * kl_loss
        return loss, {
            "reconstruction_loss": recon_loss.detach().item(),
            "kl_loss": kl_loss.detach().item(),
            "loss": loss.detach().item(),
        }

    def sample(self, condition):
        z = torch.randn(
            condition.shape[0],
            self.latent_dim,
            device=condition.device,
            dtype=condition.dtype,
        )
        z = torch.clamp(z, -0.5, 0.5)
        return self.decode(condition, z)

    def sample_n(self, condition: torch.Tensor, n):
        assert condition.dim() == 2
        condition_n = condition.repeat_interleave(n, dim=0)
        return condition_n, self.sample(condition_n)
