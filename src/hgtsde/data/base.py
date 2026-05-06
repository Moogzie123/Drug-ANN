from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import HeteroData


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_heterodata(data: HeteroData, path: Path) -> None:
    ensure_dir(path.parent)
    torch.save(data, path)


def load_heterodata(path: Path) -> Optional[HeteroData]:
    if not path.exists():
        return None
    # PyTorch 2.6 defaults to weights_only=True, which breaks loading
    # serialized torch_geometric HeteroData objects.
    return torch.load(path, map_location="cpu", weights_only=False)
