from typing import Dict

import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_link_prediction(pos_logits: torch.Tensor, neg_logits: torch.Tensor) -> Dict[str, float]:
    y_true = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)]).cpu().numpy()
    y_score = torch.sigmoid(torch.cat([pos_logits, neg_logits])).detach().cpu().numpy()
    if len(set(y_true.tolist())) < 2:
        return {"auroc": 0.5, "auprc": 0.5}
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
    }
