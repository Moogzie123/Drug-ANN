from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class CandidateBatch:
    disease: int
    positive_drugs: List[int]
    negative_drugs: List[int]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def treatment_pairs(*edge_tensors: torch.Tensor) -> set[Tuple[int, int]]:
    if not edge_tensors:
        return set()
    all_pos = torch.cat(list(edge_tensors), dim=1)
    return set(zip(all_pos[0].tolist(), all_pos[1].tolist()))


def sample_historical_candidates(
    pos_edges: torch.Tensor,
    num_drugs: int,
    treatment_set: set[Tuple[int, int]],
    max_negatives_per_positive: int = 50,
) -> List[CandidateBatch]:
    batches: List[CandidateBatch] = []
    for dis in pos_edges[1].unique().tolist():
        pos_mask = pos_edges[1] == dis
        pos_drugs = pos_edges[0][pos_mask].tolist()
        neg_drugs = [d for d in range(num_drugs) if (d, dis) not in treatment_set]
        cap = max_negatives_per_positive * len(pos_drugs)
        if len(neg_drugs) > cap:
            neg_drugs = np.random.choice(neg_drugs, cap, replace=False).tolist()
        batches.append(
            CandidateBatch(
                disease=int(dis),
                positive_drugs=[int(d) for d in pos_drugs],
                negative_drugs=[int(d) for d in neg_drugs],
            )
        )
    return batches


def flatten_candidates(batches: Sequence[CandidateBatch]) -> Tuple[List[int], List[int], List[int]]:
    drug_ids: List[int] = []
    disease_ids: List[int] = []
    labels: List[int] = []
    for batch in batches:
        drugs = batch.positive_drugs + batch.negative_drugs
        drug_ids.extend(drugs)
        disease_ids.extend([batch.disease] * len(drugs))
        labels.extend([1] * len(batch.positive_drugs) + [0] * len(batch.negative_drugs))
    return drug_ids, disease_ids, labels


def candidate_payload(model_name: str, seed: int, split_name: str, batches: Sequence[CandidateBatch]) -> dict:
    return {
        "schema_version": 1,
        "model_name": model_name,
        "seed": seed,
        "split": split_name,
        "sampling_protocol": "notebook historical: per disease, positives plus up to 50 random known-positive-filtered negatives per positive",
        "candidate_batches": [asdict(batch) for batch in batches],
    }


def canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def candidate_hash(payload: object) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def write_candidate_file(path: Path | str, payload: object) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = candidate_hash(payload)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return digest
