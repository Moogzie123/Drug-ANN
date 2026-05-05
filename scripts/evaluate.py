#!/usr/bin/env python3
"""evaluate.py -- Load best.pt, run on Hetionet test set, report MRR/Hits@K/AUC-ROC.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best.pt --device cuda
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hgtsde.config import DataConfig, ModelConfig
from hgtsde.data.hetionet import HetionetDataset
from hgtsde.models.hgtsde_model import HGTSDEModel


def split_edges(edge_index: torch.Tensor, ratios=(0.8, 0.1, 0.1), seed: int = 42):
    n = edge_index.size(1)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])
    train_idx = perm[:n_train]
    val_idx   = perm[n_train : n_train + n_val]
    test_idx  = perm[n_train + n_val :]
    return (
        edge_index[:, train_idx],
        edge_index[:, val_idx],
        edge_index[:, test_idx],
    )


@torch.no_grad()
def score_all_pairs(model, data, train_edge_type, device):
    """Score every (drug, disease) pair. Returns (n_drugs, n_diseases) matrix."""
    model.eval()
    data = data.to(device)

    z_dict   = model.encoder(data.x_dict, data.edge_index_dict)
    drug_z   = z_dict[train_edge_type[0]]
    disease_z = z_dict[train_edge_type[2]]

    ts = torch.linspace(
        0.0,
        model.cfg.sde_dt * model.cfg.sde_steps,
        model.cfg.sde_steps + 1,
        device=device,
    )
    traj      = model.sde.integrate(
        y0=drug_z, drug_embed=drug_z, ts=ts,
        method=model.cfg.sde_solver, dt=model.cfg.sde_dt,
    )
    drug_final = traj[-1]

    n_drugs    = drug_final.size(0)
    n_diseases = disease_z.size(0)

    scores = torch.zeros(n_drugs, n_diseases, device=device)
    chunk  = 64
    for i in range(0, n_drugs, chunk):
        d_chunk  = drug_final[i : i + chunk]
        c        = d_chunk.size(0)
        drug_rep = d_chunk.unsqueeze(1).expand(c, n_diseases, -1)
        dis_rep  = disease_z.unsqueeze(0).expand(c, n_diseases, -1)
        pair     = torch.cat([drug_rep, dis_rep], dim=-1)
        logits   = model.link_mlp(pair).squeeze(-1)
        scores[i : i + chunk] = torch.sigmoid(logits)

    return scores


def compute_ranking_metrics(scores, test_pairs, train_pairs):
    """Per-drug filtered MRR and Hits@K."""
    train_pos_per_drug = {}
    for src, dst in zip(train_pairs[0], train_pairs[1]):
        train_pos_per_drug.setdefault(int(src), set()).add(int(dst))

    test_pos_per_drug = {}
    for src, dst in zip(test_pairs[0], test_pairs[1]):
        test_pos_per_drug.setdefault(int(src), set()).add(int(dst))

    mrr_list, h1_list, h10_list = [], [], []

    for drug_idx, true_diseases in test_pos_per_drug.items():
        row = scores[drug_idx].copy()
        for d in train_pos_per_drug.get(drug_idx, set()):
            row[d] = -1.0
        sorted_idx = np.argsort(-row)
        for true_d in true_diseases:
            rank = int(np.where(sorted_idx == true_d)[0][0]) + 1
            mrr_list.append(1.0 / rank)
            h1_list.append(float(rank <= 1))
            h10_list.append(float(rank <= 10))

    return {
        "MRR":    float(np.mean(mrr_list))  if mrr_list else 0.0,
        "Hits@1": float(np.mean(h1_list))   if h1_list  else 0.0,
        "Hits@10": float(np.mean(h10_list)) if h10_list else 0.0,
        "n_test_pairs": len(mrr_list),
    }


def compute_auc(scores, test_pairs, n_neg_per_pos=50, seed=0):
    """AUC-ROC: test positives vs randomly sampled negatives."""
    rng = np.random.default_rng(seed)
    n_drugs, n_diseases = scores.shape
    test_set = set(zip(test_pairs[0].tolist(), test_pairs[1].tolist()))
    pos_scores, neg_scores = [], []

    for d, dis in zip(test_pairs[0], test_pairs[1]):
        d, dis = int(d), int(dis)
        pos_scores.append(scores[d, dis])
        candidates = rng.integers(0, n_diseases, size=n_neg_per_pos * 5)
        negatives  = [x for x in candidates if (d, x) not in test_set][:n_neg_per_pos]
        neg_scores.extend([scores[d, x] for x in negatives])

    y_true  = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    y_score = np.array(pos_scores + neg_scores)
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[eval] device: {device}")

    data_cfg = DataConfig(dataset="hetionet")
    dataset  = HetionetDataset(data_cfg.raw_path, data_cfg.processed_path)
    data     = dataset.process()

    train_edge_type = data_cfg.train_edge_type
    full_ei = data[train_edge_type].edge_index
    train_ei, val_ei, test_ei = split_edges(full_ei, seed=args.split_seed)
    print(
        f"[eval] total={full_ei.size(1)} "
        f"train={train_ei.size(1)} val={val_ei.size(1)} test={test_ei.size(1)}"
    )

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    bm   = ckpt.get("best_metric", ckpt.get("best_loss", "?"))
    tl   = ckpt.get("train_loss", "N/A")
    print(f"[eval] checkpoint epoch={ckpt.get('epoch','?')} best_metric={bm} train_loss={tl}")

    model_cfg = ModelConfig()
    in_dims   = {nt: data[nt].x.size(-1) for nt in data.node_types}
    model     = HGTSDEModel(metadata=data.metadata(), in_dims=in_dims, cfg=model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model     = model.to(device)

    print("[eval] Scoring all drug-disease pairs...")
    scores    = score_all_pairs(model, data, train_edge_type, device)
    scores_np = scores.cpu().numpy()

    train_np  = train_ei.numpy()
    test_np   = test_ei.numpy()

    ranking   = compute_ranking_metrics(scores_np, test_np, train_np)
    auc       = compute_auc(scores_np, test_np)

    sep = "=" * 50
    print()
    print(sep)
    print("EVALUATION RESULTS")
    print(sep)
    print(f"  MRR         : {ranking['MRR']:.4f}")
    print(f"  Hits@1      : {ranking['Hits@1']:.4f}")
    print(f"  Hits@10     : {ranking['Hits@10']:.4f}")
    print(f"  AUC-ROC     : {auc:.4f}")
    print(f"  Test pairs  : {ranking['n_test_pairs']}")
    print(sep)


if __name__ == "__main__":
    main()
