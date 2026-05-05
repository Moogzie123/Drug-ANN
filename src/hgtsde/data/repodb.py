from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
import torch
from torch_geometric.data import HeteroData

from hgtsde.data.base import ensure_dir, load_heterodata, save_heterodata


class RepoDBDataset:
    REPO_DB_URL = "https://raw.githubusercontent.com/futianfan/repoDB/master/repoDB.csv"

    def __init__(self, raw_dir: Path, processed_dir: Path, feat_dim: int = 128) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.feat_dim = feat_dim
        self.raw_csv = self.raw_dir / "repodb.csv"
        self.processed_file = self.processed_dir / "repodb_heterodata.pt"

    def download(self) -> Path:
        ensure_dir(self.raw_dir)
        if self.raw_csv.exists():
            return self.raw_csv
        resp = requests.get(self.REPO_DB_URL, timeout=30)
        resp.raise_for_status()
        self.raw_csv.write_text(resp.text)
        return self.raw_csv

    def _make_index(self, values) -> Dict[str, int]:
        uniq = sorted(set(str(v) for v in values))
        return {v: i for i, v in enumerate(uniq)}

    def process(self) -> HeteroData:
        cached = load_heterodata(self.processed_file)
        if cached is not None:
            return cached
        csv_path = self.download()
        df = pd.read_csv(csv_path)
        if "drug_name" not in df.columns or "ind_name" not in df.columns:
            raise ValueError("RepoDB CSV missing expected columns: drug_name and ind_name")

        drug_idx = self._make_index(df["drug_name"])
        disease_idx = self._make_index(df["ind_name"])

        src = torch.tensor([drug_idx[str(v)] for v in df["drug_name"]], dtype=torch.long)
        dst = torch.tensor([disease_idx[str(v)] for v in df["ind_name"]], dtype=torch.long)

        data = HeteroData()
        data["drug"].x = torch.randn(len(drug_idx), self.feat_dim)
        data["disease"].x = torch.randn(len(disease_idx), self.feat_dim)
        data["drug", "treats", "disease"].edge_index = torch.stack([src, dst], dim=0)
        data["disease", "rev_treats", "drug"].edge_index = torch.stack([dst, src], dim=0)
        data["drug", "treats", "disease"].edge_label = torch.ones(src.size(0))
        save_heterodata(data, self.processed_file)
        return data

    def get_metadata(self) -> Tuple:
        data = self.process()
        return data.metadata()
