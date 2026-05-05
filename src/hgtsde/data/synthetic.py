import torch
from torch_geometric.data import HeteroData


def build_synthetic_heterodata(
    num_drugs: int = 16,
    num_diseases: int = 20,
    num_genes: int = 24,
    feat_dim: int = 128,
) -> HeteroData:
    data = HeteroData()
    data["drug"].x = torch.randn(num_drugs, feat_dim)
    data["disease"].x = torch.randn(num_diseases, feat_dim)
    data["gene"].x = torch.randn(num_genes, feat_dim)

    num_edges = max(32, num_drugs * 2)
    src = torch.randint(0, num_drugs, (num_edges,), dtype=torch.long)
    dst = torch.randint(0, num_diseases, (num_edges,), dtype=torch.long)
    d2g_dst = torch.randint(0, num_genes, (num_edges,), dtype=torch.long)

    data["drug", "treats", "disease"].edge_index = torch.stack([src, dst], dim=0)
    data["disease", "rev_treats", "drug"].edge_index = torch.stack([dst, src], dim=0)
    data["drug", "targets", "gene"].edge_index = torch.stack([src, d2g_dst], dim=0)
    data["gene", "rev_targets", "drug"].edge_index = torch.stack([d2g_dst, src], dim=0)
    data["drug", "treats", "disease"].edge_label = torch.ones(num_edges)
    return data
