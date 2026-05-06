import shutil
from pathlib import Path
from typing import Optional, Tuple

import torch


class CheckpointManager:
    def __init__(self, ckpt_dir: Path, drive_sync_dir: Optional[Path] = None) -> None:
        self.ckpt_dir = ckpt_dir
        self.drive_sync_dir = drive_sync_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_sync_dir is not None:
            self.drive_sync_dir.mkdir(parents=True, exist_ok=True)

    def _sync_to_drive(self, checkpoint_path: Path) -> None:
        if self.drive_sync_dir is None:
            return
        target = self.drive_sync_dir / checkpoint_path.name
        shutil.copy2(checkpoint_path, target)

    def save(
        self,
        epoch: int,
        model,
        optimizer,
        scaler,
        best_loss: float,
        train_loss: float = 0.0,
        link_loss: float = 0.0,
        is_best: bool = False,
    ) -> Path:
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            # legacy key kept for backward compat
            "best_loss": best_loss,
            # explicit metric keys used by evaluate.py and the user
            "best_metric": best_loss,
            "train_loss": train_loss,
            "link_loss": link_loss,
        }
        latest_path = self.ckpt_dir / "latest.pt"
        torch.save(payload, latest_path)
        self._sync_to_drive(latest_path)
        if is_best:
            best_path = self.ckpt_dir / "best.pt"
            shutil.copy2(latest_path, best_path)
            self._sync_to_drive(best_path)
        return latest_path

    def load(
        self,
        path: Path,
        model,
        optimizer,
        scaler,
        map_location="cpu",
    ) -> Tuple[int, float]:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt.get("scaler_state", {}))
        return int(ckpt.get("epoch", 0)), float(ckpt.get("best_loss", float("inf")))
