from typing import Dict

import torch
from torch import nn
from torch_geometric.nn import HGTConv


class HGTEncoder(nn.Module):
    def __init__(
        self,
        metadata,
        in_dims: Dict[str, int],
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.ModuleDict(
            {ntype: nn.Linear(in_dim, hidden_dim) for ntype, in_dim in in_dims.items()}
        )
        self.layers = nn.ModuleList(
            [
                HGTConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    metadata=metadata,
                    heads=num_heads,
                    group="sum",
                )
                for _ in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.ModuleDict(
            {ntype: nn.Linear(hidden_dim, out_dim) for ntype in in_dims.keys()}
        )

    def forward(self, x_dict, edge_index_dict):
        h_dict = {k: torch.relu(self.input_proj[k](v)) for k, v in x_dict.items()}
        for conv in self.layers:
            h_dict = conv(h_dict, edge_index_dict)
            h_dict = {k: self.dropout(torch.relu(v)) for k, v in h_dict.items()}
        z_dict = {k: self.out_proj[k](v) for k, v in h_dict.items()}
        return z_dict
