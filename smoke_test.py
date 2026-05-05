#!/usr/bin/env python3
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hgtsde.config import DataConfig, ModelConfig
from hgtsde.data.synthetic import build_synthetic_heterodata
from hgtsde.models.hgtsde_model import HGTSDEModel
from hgtsde.train.losses import compute_total_loss


def run_smoke_test() -> None:
    torch.manual_seed(7)
    data_cfg = DataConfig(dataset="synthetic")
    model_cfg = ModelConfig()
    data = build_synthetic_heterodata(feat_dim=128)
    in_dims = {ntype: data[ntype].x.size(-1) for ntype in data.node_types}
    model = HGTSDEModel(metadata=data.metadata(), in_dims=in_dims, cfg=model_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    out = model(data, train_edge_type=data_cfg.train_edge_type)
    loss_dict = compute_total_loss(
        model_outputs=out,
        disease_latent=out["z_dict"][data_cfg.train_edge_type[2]],
        lambda_drift=0.1,
        lambda_traj_reg=0.05,
    )
    total_loss = loss_dict["total_loss"]
    if not torch.isfinite(total_loss):
        raise AssertionError(f"Non-finite loss from smoke test: {float(total_loss)}")

    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    if not torch.isfinite(grad_norm):
        raise AssertionError(f"Gradient norm is non-finite: {float(grad_norm)}")
    optimizer.step()

    if out["logits"].numel() == 0:
        raise AssertionError("Model returned empty logits for drug-disease link prediction.")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    run_smoke_test()
