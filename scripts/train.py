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
from hgtsde.data.repodb import RepoDBDataset
from hgtsde.data.synthetic import build_synthetic_heterodata
from hgtsde.models.hgtsde_model import HGTSDEModel
from hgtsde.train.trainer import train


def load_data(dataset: str, data_cfg: DataConfig):
    if dataset == "synthetic":
        return build_synthetic_heterodata(feat_dim=data_cfg.node_feature_dims["drug"])
    if dataset == "repodb":
        return RepoDBDataset(data_cfg.raw_path, data_cfg.processed_path).process()
    if dataset == "hetionet":
        return HetionetDataset(data_cfg.raw_path, data_cfg.processed_path).process()
    raise ValueError(f"Unsupported dataset: {dataset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HGT-SDE")
    parser.add_argument("--dataset", choices=["synthetic", "repodb", "hetionet"], default="synthetic")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--drive-sync-dir", type=str, default="")
    args = parser.parse_args()

    data_cfg = DataConfig(dataset=args.dataset)
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        resume_path=args.resume,
        drive_sync_dir=args.drive_sync_dir,
    )
    data = load_data(args.dataset, data_cfg)
    in_dims = {ntype: data[ntype].x.size(-1) for ntype in data.node_types}
    model = HGTSDEModel(metadata=data.metadata(), in_dims=in_dims, cfg=model_cfg)
    history = train(model=model, data=data, train_cfg=train_cfg, data_cfg=data_cfg)
    print(f"Finished training for {len(history)} epochs")


if __name__ == "__main__":
    main()
