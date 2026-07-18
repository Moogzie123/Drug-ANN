from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsde
from torch_geometric.nn import HGTConv


@dataclass(frozen=True)
class GraphSizes:
    num_drugs: int
    num_diseases: int
    num_genes: int


def graph_sizes(graph) -> GraphSizes:
    return GraphSizes(
        num_drugs=graph["drug"].num_nodes,
        num_diseases=graph["disease"].num_nodes,
        num_genes=graph["gene"].num_nodes,
    )


class HGTOnlyModel(nn.Module):
    """Notebook cell 57d7df35 HGT-only model, evaluation-only."""

    def __init__(
        self,
        sizes: GraphSizes,
        metadata,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.drug_emb = nn.Embedding(sizes.num_drugs, hidden_dim)
        self.disease_emb = nn.Embedding(sizes.num_diseases, hidden_dim)
        self.gene_emb = nn.Embedding(sizes.num_genes, hidden_dim)
        self.convs = nn.ModuleList(
            [HGTConv(hidden_dim, hidden_dim, metadata, num_heads) for _ in range(num_layers)]
        )
        self.dropout = dropout
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, data) -> Dict[str, torch.Tensor]:
        x_dict = {
            "drug": self.drug_emb.weight,
            "disease": self.disease_emb.weight,
            "gene": self.gene_emb.weight,
        }
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {
                k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                for k, v in x_dict.items()
            }
        return x_dict

    def score(self, h_d: torch.Tensor, h_dis: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_d, h_dis, h_d * h_dis, (h_d - h_dis).abs()], dim=-1)
        return self.scorer(x).squeeze(-1)

    def forward(self, data, drug_idx: torch.Tensor, disease_idx: torch.Tensor) -> torch.Tensor:
        x = self.encode(data)
        return self.score(x["drug"][drug_idx], x["disease"][disease_idx])


class BridgeSDE(nn.Module):
    """Notebook cell e11aa190 BridgeSDE, including parameter-free bridge drift."""

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, latent_dim: int, context_dim: int) -> None:
        super().__init__()
        inp = latent_dim + context_dim + 1
        self.drift_net = nn.Sequential(nn.Linear(inp, 128), nn.Tanh(), nn.Linear(128, latent_dim))
        self.diff_net = nn.Sequential(nn.Linear(inp, 128), nn.Tanh(), nn.Linear(128, latent_dim))
        self.x1: torch.Tensor | None = None
        self.context: torch.Tensor | None = None

    def f(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.x1 is None or self.context is None:
            raise RuntimeError("BridgeSDE.x1 and BridgeSDE.context must be set before integration")
        t_item = float(t.item())
        t_vec = torch.full((x.shape[0], 1), t_item, device=x.device, dtype=x.dtype)
        inp = torch.cat([x, self.context, t_vec], dim=-1)
        return (self.x1 - x) / (1 - t_item + 1e-3) + self.drift_net(inp)

    def g(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.context is None:
            raise RuntimeError("BridgeSDE.context must be set before integration")
        t_vec = torch.full((x.shape[0], 1), float(t.item()), device=x.device, dtype=x.dtype)
        inp = torch.cat([x, self.context, t_vec], dim=-1)
        return F.softplus(self.diff_net(inp)) + 1e-4


class FullHGTSDEModel(nn.Module):
    """Notebook cell e11aa190 full HGT-SDE model, evaluation-only."""

    def __init__(
        self,
        sizes: GraphSizes,
        metadata,
        hidden_dim: int = 128,
        latent_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        sde_steps: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.sde_steps = sde_steps
        self.drug_emb = nn.Embedding(sizes.num_drugs, hidden_dim)
        self.disease_emb = nn.Embedding(sizes.num_diseases, hidden_dim)
        self.gene_emb = nn.Embedding(sizes.num_genes, hidden_dim)
        self.convs = nn.ModuleList(
            [HGTConv(hidden_dim, hidden_dim, metadata, num_heads) for _ in range(num_layers)]
        )
        self.dropout = dropout
        self.drug_head = nn.Linear(hidden_dim, latent_dim * 2)
        self.disease_head = nn.Linear(hidden_dim, latent_dim * 2)
        self.context_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sde = BridgeSDE(latent_dim, hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4 + latent_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, data) -> Dict[str, torch.Tensor]:
        x_dict = {
            "drug": self.drug_emb.weight,
            "disease": self.disease_emb.weight,
            "gene": self.gene_emb.weight,
        }
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {
                k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                for k, v in x_dict.items()
            }
        return x_dict

    def time_grid(self, device: torch.device) -> torch.Tensor:
        return torch.linspace(0, 1, self.sde_steps + 1, device=device)

    def score_pairs(
        self,
        x_dict: Dict[str, torch.Tensor],
        drug_idx: torch.Tensor,
        disease_idx: torch.Tensor,
        train_mode: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_drug = x_dict["drug"][drug_idx]
        h_disease = x_dict["disease"][disease_idx]
        mu_drug, logvar_drug = self.drug_head(h_drug).chunk(2, dim=-1)
        mu_disease, logvar_disease = self.disease_head(h_disease).chunk(2, dim=-1)

        if train_mode:
            x0 = mu_disease + torch.exp(0.5 * logvar_disease) * torch.randn_like(mu_disease)
            x1 = mu_drug + torch.exp(0.5 * logvar_drug) * torch.randn_like(mu_drug)
        else:
            x0, x1 = mu_disease, mu_drug

        context = self.context_mlp(
            torch.cat([h_disease, h_drug, h_disease * h_drug, (h_disease - h_drug).abs()], dim=-1)
        )
        self.sde.x1 = x1
        self.sde.context = context
        trajectory = torchsde.sdeint(self.sde, x0, self.time_grid(x0.device), method="euler")
        xT = trajectory[-1]
        path_mean = trajectory.mean(dim=0)
        path_delta = xT - x0
        score_in = torch.cat(
            [h_drug, h_disease, h_drug * h_disease, (h_drug - h_disease).abs(), xT, path_mean, path_delta],
            dim=-1,
        )
        logits = self.scorer(score_in).squeeze(-1)
        return logits, xT, x1, trajectory


def build_hgt_only(graph) -> HGTOnlyModel:
    return HGTOnlyModel(graph_sizes(graph), graph.metadata())


def build_full_hgt_sde(graph) -> FullHGTSDEModel:
    return FullHGTSDEModel(graph_sizes(graph), graph.metadata())
