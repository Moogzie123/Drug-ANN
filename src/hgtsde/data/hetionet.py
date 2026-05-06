"""Hetionet data loader — builds a HeteroData graph with 6 edge types.

Edge types included:
  drug  -treats->    disease   (kind=treats OR palliates)
  disease-rev_treats->drug     (reverse)
  drug  -targets->   gene      (kind=binds OR upregulates OR downregulates)
  gene  -rev_targets->drug     (reverse)
  disease-associates->gene     (kind=associates)
  gene  -rev_associates->disease (reverse)
"""
import json
import bz2
from pathlib import Path
from typing import Dict, List, Set, Tuple

import requests
import torch
from torch_geometric.data import HeteroData

from hgtsde.data.base import ensure_dir, load_heterodata, save_heterodata


class HetionetDataset:
    HETIONET_URL = (
        "https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2"
    )

    # edge kinds mapped to each semantic edge type
    DRUG_DISEASE_KINDS: Set[str] = {"treats", "palliates"}
    DRUG_GENE_KINDS: Set[str] = {"binds", "upregulates", "downregulates"}
    DISEASE_GENE_KINDS: Set[str] = {"associates"}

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
        self.raw_json.write_text(bz2.decompress(resp.content).decode("utf-8"))
        return self.raw_json

    @staticmethod
    def _index_nodes(nodes: List[dict], kind_lower: str) -> Dict:
        ids = [n["identifier"] for n in nodes if n.get("kind", "").lower() == kind_lower]
        ids = sorted(ids, key=lambda x: str(x))
        return {nid: i for i, nid in enumerate(ids)}

    def process(self) -> HeteroData:
        cached = load_heterodata(self.processed_file)
        if cached is not None:
            print(f"[hetionet] Loaded cached data from {self.processed_file}")
            return cached

        json_path = self.download()
        print("[hetionet] Parsing JSON (this may take a moment)...")
        payload = json.loads(json_path.read_text())
        nodes = payload.get("nodes", [])
        edges = payload.get("edges", [])

        drugs    = self._index_nodes(nodes, "compound")
        diseases = self._index_nodes(nodes, "disease")
        genes    = self._index_nodes(nodes, "gene")

        dd_src,    dd_dst    = [], []
        dg_src,    dg_dst    = [], []
        dis_g_src, dis_g_dst = [], []

        for edge in edges:
            kind   = edge.get("kind", "")
            src_ep = edge.get("source_id")
            tgt_ep = edge.get("target_id")
            if not (isinstance(src_ep, list) and len(src_ep) == 2):
                continue
            if not (isinstance(tgt_ep, list) and len(tgt_ep) == 2):
                continue
            src_type = str(src_ep[0]).lower()
            src_id   = src_ep[1]
            tgt_type = str(tgt_ep[0]).lower()
            tgt_id   = tgt_ep[1]

            if kind in self.DRUG_DISEASE_KINDS:
                if src_type == "compound" and tgt_type == "disease":
                    if src_id in drugs and tgt_id in diseases:
                        dd_src.append(drugs[src_id])
                        dd_dst.append(diseases[tgt_id])

            elif kind in self.DRUG_GENE_KINDS:
                if src_type == "compound" and tgt_type == "gene":
                    if src_id in drugs and tgt_id in genes:
                        dg_src.append(drugs[src_id])
                        dg_dst.append(genes[tgt_id])

            elif kind in self.DISEASE_GENE_KINDS:
                if src_type == "disease" and tgt_type == "gene":
                    if src_id in diseases and tgt_id in genes:
                        dis_g_src.append(diseases[src_id])
                        dis_g_dst.append(genes[tgt_id])

        def to_ei(src, dst):
            if not src:
                return torch.empty((2, 0), dtype=torch.long)
            return torch.tensor([src, dst], dtype=torch.long)

        dd_ei    = to_ei(dd_src,    dd_dst)
        dg_ei    = to_ei(dg_src,    dg_dst)
        dis_g_ei = to_ei(dis_g_src, dis_g_dst)

        torch.manual_seed(0)
        data = HeteroData()
        data["drug"].x    = torch.randn(len(drugs),    self.feat_dim)
        data["disease"].x = torch.randn(len(diseases), self.feat_dim)
        data["gene"].x    = torch.randn(len(genes),    self.feat_dim)

        data["drug",    "treats",         "disease"].edge_index = dd_ei
        data["disease", "rev_treats",     "drug"   ].edge_index = dd_ei.flip(0)
        data["drug",    "targets",        "gene"   ].edge_index = dg_ei
        data["gene",    "rev_targets",    "drug"   ].edge_index = dg_ei.flip(0)
        data["disease", "associates",     "gene"   ].edge_index = dis_g_ei
        data["gene",    "rev_associates", "disease"].edge_index = dis_g_ei.flip(0)

        data["drug", "treats", "disease"].edge_label = torch.ones(dd_ei.size(1))

        ensure_dir(self.processed_dir)
        save_heterodata(data, self.processed_file)

        print(f"[hetionet] drugs={len(drugs)} diseases={len(diseases)} genes={len(genes)}")
        print(f"[hetionet] drug-disease={dd_ei.size(1)} drug-gene={dg_ei.size(1)} disease-gene={dis_g_ei.size(1)}")
        return data

    def get_metadata(self) -> Tuple:
        data = self.process()
        return data.metadata()
