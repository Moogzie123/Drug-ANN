from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import torch


REQUIRED_MEMBERS: Tuple[str, ...] = (
    "results/hgt_only_best.pt",
    "results/hgt_sde_best.pt",
    "results/hgt_only_cold_start.json",
    "results/hgt_sde_full_cold_start.json",
    "data/processed/hetionet_hgt_graph.pt",
    "data/splits/train_edges.pt",
    "data/splits/val_edges.pt",
    "data/splits/test_edges.pt",
    "data/splits/treatment_edges.pt",
)

EXPECTED_MEMBER_SHA256: Mapping[str, str] = {
    "results/hgt_only_best.pt": "22eae8c73dc08a31748f4759ed26fb2ecef37a4178234fe995aaa505c03bf5e9",
    "results/hgt_sde_best.pt": "58db543a61ee882848bc688d22472c1dddbb0b24f82a821f266e34e3d7f534ca",
    "results/hgt_only_cold_start.json": "04ff36ce4693d098fcb08d6e0550156f4ee98667e943e1f08fe6d13dd6fada3a",
    "results/hgt_sde_full_cold_start.json": "425310a343eabfb5852bd096b707a9eb6189c129b8b340af2cb09bfbabb1c8c6",
    "data/processed/hetionet_hgt_graph.pt": "2d7bd1f7017b54473329723bda29b3a495faf8b7eb8777996747964b86447e1d",
    "data/splits/train_edges.pt": "cf51f0181b3e8903d575ddf8b8f9d5ae35f9a834fcaf97fe0a08342f43d82c8d",
    "data/splits/val_edges.pt": "dc556e298532005e0ea646eb9bee693d33898c3ff6db4e3eb517299e07082402",
    "data/splits/test_edges.pt": "3985494ad3eb052e068990b270bcfe66c446cea1890ed5eae2338267778e9055",
    "data/splits/treatment_edges.pt": "ddfcbfd2200d37b66fa50ee687c53c3d86d4a7ab52f82fbc20af87c53a125bc1",
}

TREATMENT_EDGE_TYPES = {
    ("drug", "treats", "disease"),
    ("disease", "rev_treats", "drug"),
}


@dataclass(frozen=True)
class HistoricalPaths:
    root: Path
    graph: Path
    hgt_only_checkpoint: Path
    hgt_sde_full_checkpoint: Path
    train_edges: Path
    val_edges: Path
    test_edges: Path
    treatment_edges: Path


class ExtractedArtifacts(AbstractContextManager["ExtractedArtifacts"]):
    """Extract selected historical ZIP members into a temporary directory."""

    def __init__(self, zip_path: Path | str, members: Iterable[str] = REQUIRED_MEMBERS):
        self.zip_path = Path(zip_path)
        self.members = tuple(members)
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self.root: Path | None = None

    def __enter__(self) -> "ExtractedArtifacts":
        self._tmp = tempfile.TemporaryDirectory(prefix="hgt_sde_recovery_")
        self.root = Path(self._tmp.name)
        with zipfile.ZipFile(self.zip_path) as zf:
            names = set(zf.namelist())
            missing = sorted(set(self.members) - names)
            if missing:
                raise FileNotFoundError(f"Missing archive members: {missing}")
            for member in self.members:
                zf.extract(member, self.root)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
        self.root = None
        self._tmp = None

    @property
    def paths(self) -> HistoricalPaths:
        if self.root is None:
            raise RuntimeError("Artifacts are only available inside the context manager")
        return HistoricalPaths(
            root=self.root,
            graph=self.root / "data/processed/hetionet_hgt_graph.pt",
            hgt_only_checkpoint=self.root / "results/hgt_only_best.pt",
            hgt_sde_full_checkpoint=self.root / "results/hgt_sde_best.pt",
            train_edges=self.root / "data/splits/train_edges.pt",
            val_edges=self.root / "data/splits/val_edges.pt",
            test_edges=self.root / "data/splits/test_edges.pt",
            treatment_edges=self.root / "data/splits/treatment_edges.pt",
        )


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_archive_member(zip_path: Path | str, member: str) -> str:
    h = hashlib.sha256()
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def archive_inventory(zip_path: Path | str) -> Dict[str, Dict[str, object]]:
    with zipfile.ZipFile(zip_path) as zf:
        return {
            info.filename: {
                "size": info.file_size,
                "sha256": sha256_archive_member(zip_path, info.filename),
            }
            for info in zf.infolist()
        }


def validate_expected_members(zip_path: Path | str) -> Dict[str, str]:
    observed = {m: sha256_archive_member(zip_path, m) for m in REQUIRED_MEMBERS}
    mismatches = {
        m: digest
        for m, digest in observed.items()
        if EXPECTED_MEMBER_SHA256.get(m) != digest
    }
    if mismatches:
        raise AssertionError(f"Archive checksum mismatch: {mismatches}")
    return observed


def load_tensor(path: Path | str) -> torch.Tensor:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_graph(path: Path | str):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_checkpoint(path: Path | str) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_json(path: Path | str) -> Dict[str, float]:
    with Path(path).open() as f:
        return json.load(f)


def load_splits(paths: HistoricalPaths) -> Dict[str, torch.Tensor]:
    return {
        "train": load_tensor(paths.train_edges),
        "validation": load_tensor(paths.val_edges),
        "test": load_tensor(paths.test_edges),
        "treatment": load_tensor(paths.treatment_edges),
    }


def verify_split_integrity(splits: Mapping[str, torch.Tensor]) -> Dict[str, object]:
    expected_shapes = {
        "train": (2, 781),
        "validation": (2, 196),
        "test": (2, 168),
        "treatment": (2, 1145),
    }
    for name, shape in expected_shapes.items():
        observed = tuple(splits[name].shape)
        if observed != shape:
            raise AssertionError(f"{name} shape {observed} != {shape}")

    train_diseases = set(splits["train"][1].tolist())
    test_diseases = set(splits["test"][1].tolist())
    val_diseases = set(splits["validation"][1].tolist())
    overlap = train_diseases & test_diseases
    if overlap:
        raise AssertionError(f"Positive train/test disease overlap: {sorted(overlap)}")
    if len(test_diseases) != 18:
        raise AssertionError(f"Expected 18 held-out test diseases, saw {len(test_diseases)}")

    merged = torch.cat([splits["train"], splits["validation"], splits["test"]], dim=1)
    if sorted(map(tuple, merged.t().tolist())) != sorted(map(tuple, splits["treatment"].t().tolist())):
        raise AssertionError("Train/validation/test splits do not reconstruct treatment edges")

    return {
        "train_shape": list(splits["train"].shape),
        "validation_shape": list(splits["validation"].shape),
        "test_shape": list(splits["test"].shape),
        "treatment_shape": list(splits["treatment"].shape),
        "held_out_test_diseases": len(test_diseases),
        "train_test_disease_overlap": len(overlap),
        "validation_test_disease_overlap": len(val_diseases & test_diseases),
    }


def verify_treatment_edges_excluded(graph) -> List[Tuple[str, str, str]]:
    edge_types = list(graph.edge_index_dict.keys())
    present = [edge_type for edge_type in edge_types if edge_type in TREATMENT_EDGE_TYPES]
    if present:
        raise AssertionError(f"Treatment edge types remain in graph: {present}")
    return edge_types


def state_shape_map(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, Tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in state_dict.items() if hasattr(v, "shape")}


def assert_state_shapes_match(model: torch.nn.Module, checkpoint: Mapping[str, torch.Tensor]) -> None:
    model_shapes = state_shape_map(model.state_dict())
    ckpt_shapes = state_shape_map(checkpoint)
    if model_shapes != ckpt_shapes:
        missing = sorted(set(ckpt_shapes) - set(model_shapes))
        extra = sorted(set(model_shapes) - set(ckpt_shapes))
        changed = sorted(k for k in set(model_shapes) & set(ckpt_shapes) if model_shapes[k] != ckpt_shapes[k])
        raise AssertionError(
            "Checkpoint shapes do not match reconstructed class: "
            f"missing_in_model={missing}, extra_in_model={extra}, changed={changed[:20]}"
        )
