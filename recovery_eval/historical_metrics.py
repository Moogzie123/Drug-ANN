from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_calibration_error(scores_np: np.ndarray, labels_np: np.ndarray, bins: int = 10) -> float:
    probs = 1 / (1 + np.exp(-np.clip(scores_np, -500, 500)))
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / len(probs)) * abs(probs[mask].mean() - labels_np[mask].mean())
    return float(ece)


def sampled_retrieval_metrics(
    scores_np: np.ndarray,
    labels_np: np.ndarray,
    disease_idx_list: Sequence[int],
) -> Dict[str, float]:
    per_disease = defaultdict(list)
    for score, label, disease in zip(scores_np, labels_np, disease_idx_list):
        per_disease[int(disease)].append((float(score), int(label)))

    reciprocal_ranks = []
    hits1 = []
    hits5 = []
    hits10 = []
    for entries in per_disease.values():
        for rank, (_, label) in enumerate(sorted(entries, key=lambda x: x[0], reverse=True), 1):
            if label == 1:
                reciprocal_ranks.append(1.0 / rank)
                hits1.append(rank <= 1)
                hits5.append(rank <= 5)
                hits10.append(rank <= 10)

    return {
        "MRR": round(float(np.mean(reciprocal_ranks)), 4),
        "Hits@1": round(float(np.mean(hits1)), 4),
        "Hits@5": round(float(np.mean(hits5)), 4),
        "Hits@10": round(float(np.mean(hits10)), 4),
    }


def compute_historical_metrics(
    scores_np: np.ndarray,
    labels_np: np.ndarray,
    disease_idx_list: Sequence[int],
    include_ece: bool,
) -> Dict[str, float]:
    metrics = {
        "AUROC": round(float(roc_auc_score(labels_np, scores_np)), 4),
        "AUPRC": round(float(average_precision_score(labels_np, scores_np)), 4),
    }
    metrics.update(sampled_retrieval_metrics(scores_np, labels_np, disease_idx_list))
    if include_ece:
        metrics["ECE"] = round(expected_calibration_error(scores_np, labels_np), 4)
    return metrics
