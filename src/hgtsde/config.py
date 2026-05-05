from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class ModelConfig:
    hidden_dim: int = 64
    out_dim: int = 64
    num_heads: int = 2
    num_layers: int = 2
    sde_dt: float = 0.1
    sde_steps: int = 8
    sde_solver: str = "reversible_heun"
    dropout: float = 0.1


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 1
    num_epochs: int = 20
    grad_clip_norm: float = 1.0
    amp_enabled: bool = True
    lambda_drift: float = 0.1
    lambda_traj_reg: float = 0.05
    checkpoint_dir: str = "checkpoints"
    resume_path: str = ""
    save_every: int = 1
    neg_ratio: int = 5  # negatives per positive edge during training
    drive_sync_dir: str = ""
    device: str = "cuda"


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    dataset: str = "repodb"
    train_edge_type: Tuple[str, str, str] = ("drug", "treats", "disease")
    reverse_edge_type: Tuple[str, str, str] = ("disease", "rev_treats", "drug")
    node_feature_dims: Dict[str, int] = field(
        default_factory=lambda: {"drug": 128, "disease": 128, "gene": 128}
    )
    split_ratios: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])

    @property
    def raw_path(self) -> Path:
        return Path(self.raw_dir)

    @property
    def processed_path(self) -> Path:
        return Path(self.processed_dir)
