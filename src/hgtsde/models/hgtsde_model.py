from typing import Dict, Optional, Tuple

import torch
from torch import nn

from hgtsde.config import ModelConfig
from hgtsde.models.hgt_encoder import HGTEncoder
from hgtsde.models.neural_sde import DrugConditionedLatentSDE


class HGTSDEModel(nn.Module):
    def __init__(self, metadata, in_dims: Dict[str, int], cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = HGTEncoder(
            metadata=metadata,
            in_dims=in_dims,
            hidden_dim=cfg.hidden_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        )
        self.sde = DrugConditionedLatentSDE(cfg.out_dim, cfg.out_dim)
        self.link_mlp = nn.Sequential(
            nn.Linear(cfg.out_dim * 2, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def decode_links(
        self,
        drug_latent: torch.Tensor,
        disease_latent: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Score (drug, disease) pairs indexed by edge_index."""
        src, dst = edge_index
        pair = torch.cat([drug_latent[src], disease_latent[dst]], dim=-1)
        return self.link_mlp(pair).squeeze(-1)

    def forward(
        self,
        data,
        train_edge_type: Tuple[str, str, str],
        edge_label_index: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            data: HeteroData (full graph or mini-batch from LinkNeighborLoader)
            train_edge_type: e.g. ("drug", "treats", "disease")
            edge_label_index: (2, N) edges to score for link prediction.
                If None, falls back to data[train_edge_type].edge_index.
                Pass batch[train_edge_type].edge_label_index during training.
        """
        z_dict = self.encoder(data.x_dict, data.edge_index_dict)
        drug_z = z_dict[train_edge_type[0]]    # (B_drug, D)
        disease_z = z_dict[train_edge_type[2]] # (B_dis, D)

        ts = torch.linspace(
            0.0,
            self.cfg.sde_dt * self.cfg.sde_steps,
            self.cfg.sde_steps + 1,
            device=drug_z.device,
        )
        traj = self.sde.integrate(
            y0=drug_z,
            drug_embed=drug_z,
            ts=ts,
            method=self.cfg.sde_solver,
            dt=self.cfg.sde_dt,
        )          # (T+1, B_drug, D)
        drug_final = traj[-1]  # (B_drug, D)

        # Determine which edges to score
        if edge_label_index is not None:
            score_edges = edge_label_index
        else:
            score_edges = data[train_edge_type].edge_index

        logits = self.decode_links(drug_final, disease_z, score_edges)

        return {
            "z_dict": z_dict,
            "drug_traj": traj,
            "drug_init": drug_z,
            "drug_final": drug_final,
            "logits": logits,
            "edge_index": score_edges,
        }
