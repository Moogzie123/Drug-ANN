from typing import Dict

import torch
import torch.nn.functional as F


def sample_negative_edges(
    num_src: int, num_dst: int, num_samples: int, device: torch.device
) -> torch.Tensor:
    src = torch.randint(0, num_src, (num_samples,), device=device)
    dst = torch.randint(0, num_dst, (num_samples,), device=device)
    return torch.stack([src, dst], dim=0)


def compute_total_loss(
    model_outputs: Dict[str, torch.Tensor],
    disease_latent: torch.Tensor,
    lambda_drift: float = 0.1,
    lambda_traj_reg: float = 0.05,
) -> Dict[str, torch.Tensor]:
    logits_pos = model_outputs["logits"]
    edge_index = model_outputs["edge_index"]
    drug_final = model_outputs["drug_final"]
    traj = model_outputs["drug_traj"]

    num_neg = edge_index.size(1)
    neg_edge_index = sample_negative_edges(
        num_src=drug_final.size(0),
        num_dst=disease_latent.size(0),
        num_samples=num_neg,
        device=drug_final.device,
    )
    logits_neg = model_outputs["z_dict"]["drug"][neg_edge_index[0]]
    logits_neg = torch.cat([logits_neg, disease_latent[neg_edge_index[1]]], dim=-1)

    pos_labels = torch.ones_like(logits_pos)
    neg_scores = (logits_neg[:, : drug_final.size(1)] * logits_neg[:, drug_final.size(1) :]).sum(-1)
    neg_labels = torch.zeros_like(neg_scores)
    link_loss = F.binary_cross_entropy_with_logits(logits_pos, pos_labels)
    link_loss = link_loss + F.binary_cross_entropy_with_logits(neg_scores, neg_labels)

    drift_target = model_outputs["z_dict"]["drug"] - drug_final
    drift_match = F.mse_loss(drift_target, torch.zeros_like(drift_target))

    traj_reg = ((traj[1:] - traj[:-1]) ** 2).mean()

    total = link_loss + lambda_drift * drift_match + lambda_traj_reg * traj_reg
    return {
        "total_loss": total,
        "link_loss": link_loss.detach(),
        "drift_loss": drift_match.detach(),
        "traj_reg": traj_reg.detach(),
    }
