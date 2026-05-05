from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm import trange

from hgtsde.checkpointing.manager import CheckpointManager
from hgtsde.config import DataConfig, TrainConfig
from hgtsde.models.hgtsde_model import HGTSDEModel
from hgtsde.train.losses import compute_total_loss


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(
    model: HGTSDEModel,
    data,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
) -> Dict[str, float]:
    device = _resolve_device(train_cfg.device)
    model = model.to(device)
    data = data.to(device)

    optimizer = AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scaler = GradScaler(enabled=train_cfg.amp_enabled and device.type == "cuda")

    ckpt_mgr = CheckpointManager(
        ckpt_dir=Path(train_cfg.checkpoint_dir),
        drive_sync_dir=Path(train_cfg.drive_sync_dir) if train_cfg.drive_sync_dir else None,
    )
    start_epoch = 0
    best_loss = float("inf")
    if train_cfg.resume_path:
        start_epoch, best_loss = ckpt_mgr.load(
            path=Path(train_cfg.resume_path),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )

    train_edge_type: Tuple[str, str, str] = data_cfg.train_edge_type
    history = {}
    for epoch in trange(start_epoch, train_cfg.num_epochs, desc="Training"):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=scaler.is_enabled()):
            out = model(data, train_edge_type=train_edge_type)
            losses = compute_total_loss(
                out,
                disease_latent=out["z_dict"][train_edge_type[2]],
                lambda_drift=train_cfg.lambda_drift,
                lambda_traj_reg=train_cfg.lambda_traj_reg,
            )
        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        total_loss = float(losses["total_loss"].detach().cpu())
        history[f"epoch_{epoch}_loss"] = total_loss
        is_best = total_loss < best_loss
        best_loss = min(best_loss, total_loss)

        if (epoch + 1) % train_cfg.save_every == 0:
            ckpt_mgr.save(
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                best_loss=best_loss,
                is_best=is_best,
            )
    return history
