import json
from pathlib import Path
from typing import Dict, Tuple

import requests
import torch
from torch_geometric.data import HeteroData

from hgtsde.data.base import ensure_dir, load_heterodata, save_heterodata


class HetionetDataset:
    HETIONET_URL = "https://raw.githubusercontent.com/hetio/hetionet/main/hetnet/json/hetionet-v1.0.json"

    def __init__(self, raw_dir: Path, processed_dir: Path, feat_dim: int = 128) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.feat_dim = feat_dim
        self.raw_json = self.raw_dir / "hetionet-v1.0.json"
        self.processed_file = self.processed_dir / "hetionet_heterodata.pt"

    def download(self) -> Path:
        ensure_dir(self.raw_dir)
        if self.raw_json.exists():
            return self.raw_json
        resp = requests.get(self.HETIONET_URL, timeout=60)
        resp.raise_for_status()
        self.raw_json.write_text(resp.text)
        return self.raw_json

    @staticmethod
    def _map_nodes(nodes, kind: str) -> Dict[str, int]:
        ids = sorted([n["identifier"] for n in nodes if n.get("kind", "").lower() == kind])
        return {node_id: i for i, node_id in enumerate(ids)}

    def process(self) -> HeteroData:
        cached = load_heterodata(self.processed_file)
        if cached is not None:
            return cached
        json_path = self.download()
        payload = json.loads(json_path.read_text())
        nodes = payload.get("nodes", [])
        edges = payload.get("edges", [])

        drugs = self._map_nodes(nodes, "compound")
        diseases = self._map_nodes(nodes, "disease")
        genes = self._map_nodes(nodes, "gene")

        def build_edges(source_kind: str, target_kind: str):
            srcs, dsts = [], []
            for edge in edges:
                src = edge.get("source_id")
                dst = edge.get("target_id")
                if source_kind == "compound" and src in drugs and target_kind == "disease" and dst in diseases:
                    srcs.append(drugs[src])
                    dsts.append(diseases[dst])
                if source_kind == "compound" and src in drugs and target_kind == "gene" and dst in genes:
                    srcs.append(drugs[src])
                    dsts.append(genes[dst])
            if not srcs:
                return torch.empty((2, 0), dtype=torch.long)
            return torch.tensor([srcs, dsts], dtype=torch.long)

        dd_edge = build_edges("compound", "disease")
        dg_edge = build_edges("compound", "gene")

        data = HeteroData()
        data["drug"].x = torch.randn(len(drugs), self.feat_dim)
        data["disease"].x = torch.randn(len(diseases), self.feat_dim)
        data["gene"].x = torch.randn(len(genes), self.feat_dim)
        data["drug", "treats", "disease"].edge_index = dd_edge
        data["disease", "rev_treats", "drug"].edge_index = dd_edge.flip(0)
        data["drug", "targets", "gene"].edge_index = dg_edge
        data["gene", "rev_targets", "drug"].edge_index = dg_edge.flip(0)
        data["drug", "treats", "disease"].edge_label = torch.ones(dd_edge.size(1))
        save_heterodata(data, self.processed_file)
        return data

    def get_metadata(self) -> Tuple:
        data = self.process()
        return data.metadata()
