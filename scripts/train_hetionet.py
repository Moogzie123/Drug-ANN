#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hgtsde.config import DataConfig, ModelConfig, TrainConfig
from hgtsde.data.hetionet import HetionetDataset
from hgtsde.models.hgtsde_model import HGTSDEModel
from hgtsde.train.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HGT-SDE on Hetionet only.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--drive-sync-dir", type=str, default="")
    args = parser.parse_args()

    data_cfg = DataConfig(dataset="hetionet")
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        resume_path=args.resume,
        drive_sync_dir=args.drive_sync_dir,
        device=args.device,
    )

    data = HetionetDataset(data_cfg.raw_path, data_cfg.processed_path).process()
    in_dims = {ntype: data[ntype].x.size(-1) for ntype in data.node_types}
    model = HGTSDEModel(metadata=data.metadata(), in_dims=in_dims, cfg=model_cfg)
    history = train(model=model, data=data, train_cfg=train_cfg, data_cfg=data_cfg)
    print(f"Finished Hetionet training for {len(history)} epochs")


if __name__ == "__main__":
    main()
