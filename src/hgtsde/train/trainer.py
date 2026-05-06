from pathlib import Path
from typing import Dict, Set, Tuple

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import trange

from hgtsde.checkpointing.manager import CheckpointManager
from hgtsde.config import DataConfig, TrainConfig
from hgtsde.models.hgtsde_model import HGTSDEModel
from hgtsde.train.losses import compute_total_loss


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _split_edges(edge_index: torch.Tensor, ratios=(0.8, 0.1, 0.1), seed: int = 42):
    n = edge_index.size(1)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])
    train_idx = perm[:n_train]
    val_idx   = perm[n_train : n_train + n_val]
    test_idx  = perm[n_train + n_val :]
    return (
        edge_index[:, train_idx],
        edge_index[:, val_idx],
        edge_index[:, test_idx],
    )


def _build_known_pos(train_ei: torch.Tensor, val_ei: torch.Tensor) -> Set[Tuple[int,int]]:
    known = set()
    for ei in (train_ei, val_ei):
        for s, d in zip(ei[0].tolist(), ei[1].tolist()):
            known.add((s, d))
    return known


def _sample_negatives(
    n_neg: int,
    n_drugs: int,
    n_diseases: int,
    known_pos: Set[Tuple[int,int]],
    device: torch.device,
) -> torch.Tensor:
    """Sample n_neg random drug-disease pairs not in known_pos."""
    negs = []
    attempts = 0
    while len(negs) < n_neg and attempts < n_neg * 20:
        d = torch.randint(0, n_drugs,    (1,)).item()
        dis = torch.randint(0, n_diseases, (1,)).item()
        if (d, dis) not in known_pos:
            negs.append([d, dis])
        attempts += 1
    if not negs:
        # fallback: accept any pair
        d   = torch.randint(0, n_drugs,    (n_neg,))
        dis = torch.randint(0, n_diseases, (n_neg,))
        negs = torch.stack([d, dis], dim=0).T.tolist()
    arr = torch.tensor(negs[:n_neg], dtype=torch.long, device=device).T  # (2, n_neg)
    return arr


def _epoch_step(
    model: HGTSDEModel,
    data,
    train_ei: torch.Tensor,
    known_pos: Set[Tuple[int,int]],
    optimizer,
    scaler: GradScaler,
    train_cfg: TrainConfig,
    train_edge_type: Tuple[str,str,str],
    device: torch.device,
) -> Dict[str, float]:
    """One full pass over training edges with mini-batch gradient updates."""
    model.train()
    n_drugs    = data[train_edge_type[0]].x.size(0)
    n_diseases = data[train_edge_type[2]].x.size(0)
    neg_ratio  = train_cfg.neg_ratio

    # Shuffle training positive edges
    perm = torch.randperm(train_ei.size(1), device=device)
    pos_shuffled = train_ei[:, perm]

    half_bs = max(train_cfg.batch_size // (1 + neg_ratio), 1)

    epoch_totals  = []
    epoch_links   = []
    epoch_drifts  = []
    epoch_trajs   = []

    for start in range(0, train_ei.size(1), half_bs):
        pos_batch = pos_shuffled[:, start : start + half_bs]     # (2, bs_pos)
        bs_pos    = pos_batch.size(1)
        bs_neg    = bs_pos * neg_ratio

        neg_batch = _sample_negatives(bs_neg, n_drugs, n_diseases, known_pos, device)

        edge_label_index = torch.cat([pos_batch, neg_batch], dim=1)  # (2, bs_pos+bs_neg)
        edge_label = torch.cat([
            torch.ones(bs_pos,  device=device),
            torch.zeros(bs_neg, device=device),
        ])

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=scaler.is_enabled()):
            out = model(data, train_edge_type=train_edge_type, edge_label_index=edge_label_index)
            losses = compute_total_loss(
                model_outputs=out,
                edge_labels=edge_label,
                lambda_drift=train_cfg.lambda_drift,
                lambda_traj_reg=train_cfg.lambda_traj_reg,
            )

        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        epoch_totals.append(float(losses["total_loss"].detach()))
        epoch_links.append(float(losses["link_loss"].detach()))
        epoch_drifts.append(float(losses["drift_loss"].detach()))
        epoch_trajs.append(float(losses["traj_reg"].detach()))

    n = len(epoch_totals) or 1
    return {
        "total":  sum(epoch_totals) / n,
        "link":   sum(epoch_links)  / n,
        "drift":  sum(epoch_drifts) / n,
        "traj":   sum(epoch_trajs)  / n,
        "batches": n,
    }


@torch.no_grad()
def _val_loss(
    model: HGTSDEModel,
    data,
    val_ei: torch.Tensor,
    known_pos: Set[Tuple[int,int]],
    train_cfg: TrainConfig,
    train_edge_type: Tuple[str,str,str],
    device: torch.device,
) -> float:
    model.eval()
    n_drugs    = data[train_edge_type[0]].x.size(0)
    n_diseases = data[train_edge_type[2]].x.size(0)
    neg_ratio  = train_cfg.neg_ratio
    bs_neg     = val_ei.size(1) * neg_ratio
    neg_batch  = _sample_negatives(bs_neg, n_drugs, n_diseases, known_pos, device)
    edge_label_index = torch.cat([val_ei, neg_batch], dim=1)
    edge_label = torch.cat([
        torch.ones(val_ei.size(1), device=device),
        torch.zeros(bs_neg,        device=device),
    ])
    out = model(data, train_edge_type=train_edge_type, edge_label_index=edge_label_index)
    losses = compute_total_loss(
        out, edge_label,
        lambda_drift=train_cfg.lambda_drift,
        lambda_traj_reg=train_cfg.lambda_traj_reg,
    )
    return float(losses["total_loss"])


def train(
    model: HGTSDEModel,
    data,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
) -> Dict:
    device = _resolve_device(train_cfg.device)
    model  = model.to(device)
    data   = data.to(device)

    train_edge_type: Tuple[str,str,str] = data_cfg.train_edge_type
    full_ei = data[train_edge_type].edge_index

    train_ei, val_ei, test_ei = _split_edges(full_ei)
    known_pos = _build_known_pos(train_ei, val_ei)
    print(
        f"[data] train={train_ei.size(1)} val={val_ei.size(1)} test={test_ei.size(1)} edges | "
        f"neg_ratio={train_cfg.neg_ratio}"
    )

    optimizer = AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scaler    = GradScaler("cuda", enabled=train_cfg.amp_enabled and device.type == "cuda")
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg.num_epochs, eta_min=train_cfg.lr * 0.01)

    ckpt_mgr = CheckpointManager(
        ckpt_dir=Path(train_cfg.checkpoint_dir),
        drive_sync_dir=Path(train_cfg.drive_sync_dir) if train_cfg.drive_sync_dir else None,
    )
    start_epoch = 0
    best_loss   = float("inf")
    if train_cfg.resume_path:
        start_epoch, best_loss = ckpt_mgr.load(
            path=Path(train_cfg.resume_path),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )

    history: Dict = {}
    for epoch in trange(start_epoch, train_cfg.num_epochs, desc="Training"):
        stats = _epoch_step(
            model, data, train_ei, known_pos, optimizer, scaler, train_cfg,
            train_edge_type, device,
        )
        val_loss = _val_loss(model, data, val_ei, known_pos, train_cfg, train_edge_type, device)
        scheduler.step()

        print(
            f"Epoch {epoch+1:04d}/{train_cfg.num_epochs} | "
            f"train_total={stats['total']:.4f} link={stats['link']:.4f} "
            f"drift={stats['drift']:.4f} traj={stats['traj']:.4f} | "
            f"val={val_loss:.4f} | batches={stats['batches']}"
        )

        history[epoch] = {**stats, "val_loss": val_loss}
        is_best = stats["total"] < best_loss
        best_loss = min(best_loss, stats["total"])

        if (epoch + 1) % train_cfg.save_every == 0:
            ckpt_mgr.save(
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                best_loss=best_loss,
                train_loss=stats["total"],
                link_loss=stats["link"],
                is_best=is_best,
            )

    return history
