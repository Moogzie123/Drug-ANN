from typing import Optional

import torch
import torchsde
from torch import nn


class DrugConditionedLatentSDE(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, latent_dim: int, control_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.control_net = nn.Sequential(
            nn.Linear(control_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.drift_net = nn.Sequential(
            nn.Linear(latent_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.diffusion = nn.Parameter(torch.full((latent_dim,), 0.1))
        self._control: Optional[torch.Tensor] = None

    def set_control(self, drug_embed: torch.Tensor) -> None:
        self._control = self.control_net(drug_embed)

    def f(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self._control is None:
            raise RuntimeError("Control signal is not set. Call set_control before integration.")
        if self._control.shape != y.shape:
            control = self._control.expand_as(y)
        else:
            control = self._control
        tvec = torch.full((y.size(0), 1), float(t), device=y.device, dtype=y.dtype)
        return self.drift_net(torch.cat([y, control, tvec], dim=-1))

    def g(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.diffusion).unsqueeze(0).expand_as(y)

    def integrate(
        self,
        y0: torch.Tensor,
        drug_embed: torch.Tensor,
        ts: torch.Tensor,
        method: str = "reversible_heun",
        dt: float = 0.1,
    ) -> torch.Tensor:
        self.set_control(drug_embed)
        try:
            return torchsde.sdeint(self, y0, ts, method=method, dt=dt)
        except (ValueError, RuntimeError):
            # Fallback when reversible_heun is unavailable in torchsde build.
            return torchsde.sdeint(self, y0, ts, method="srk", dt=dt)
