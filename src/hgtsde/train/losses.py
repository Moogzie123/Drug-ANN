from typing import Dict

import torch
import torch.nn.functional as F


def compute_total_loss(
    model_outputs: Dict[str, torch.Tensor],
    edge_labels: torch.Tensor,
    lambda_drift: float = 0.1,
    lambda_traj_reg: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    Args:
        model_outputs: dict returned by HGTSDEModel.forward()
        edge_labels: (N,) float tensor — 1 for positive pairs, 0 for negatives
                     provided by LinkNeighborLoader neg sampling
        lambda_drift: weight for Schrodinger Bridge drift-matching term
        lambda_traj_reg: weight for SDE trajectory smoothness regulariser
    """
    logits = model_outputs["logits"]          # (N,)
    drug_final = model_outputs["drug_final"]   # (B_drug, D)
    drug_init = model_outputs["drug_init"]     # (B_drug, D)
    traj = model_outputs["drug_traj"]          # (T+1, B_drug, D)

    # --- 1. Link-prediction BCE (pos + neg edges from loader) ---
    link_loss = F.binary_cross_entropy_with_logits(logits, edge_labels.float())

    # --- 2. Schrodinger Bridge drift-matching ---
    # Penalise the SDE for not converging: final state should be close to a
    # "target" direction.  We use the squared L2 between final and initial
    # drug embedding as a surrogate for the KL term in the entropic OT objective.
    # This encourages non-trivial transport without imposing a fixed target.
    drift_match = F.mse_loss(drug_final, drug_init.detach())

    # --- 3. Trajectory smoothness (latent regularisation) ---
    # Penalise large jumps along the SDE path — acts as a Schrodinger Bridge
    # kinetic-energy / path-entropy regulariser.
    traj_reg = ((traj[1:] - traj[:-1]) ** 2).mean()

    total = link_loss + lambda_drift * drift_match + lambda_traj_reg * traj_reg
    return {
        "total_loss": total,
        "link_loss": link_loss.detach(),
        "drift_loss": drift_match.detach(),
        "traj_reg": traj_reg.detach(),
    }
