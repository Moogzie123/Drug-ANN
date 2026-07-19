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


CANDIDATE_SCHEMA_VERSION = 2
CANDIDATE_SAMPLING_PROTOCOL_VERSION = "historical-v1"
CANDIDATE_SAMPLING_PROTOCOL = (
    "notebook historical: per disease, positives plus up to 50 random "
    "known-positive-filtered negatives per positive"
)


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


def candidate_payload(seed: int, split_name: str, batches: Sequence[CandidateBatch]) -> dict:
    return {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "sampling_protocol_version": CANDIDATE_SAMPLING_PROTOCOL_VERSION,
        "seed": seed,
        "split": split_name,
        "sampling_protocol": CANDIDATE_SAMPLING_PROTOCOL,
        "candidate_batches": [asdict(batch) for batch in batches],
    }


def candidate_hash_projection(payload: dict) -> dict:
    return {
        "sampling_protocol_version": payload["sampling_protocol_version"],
        "seed": payload["seed"],
        "split": payload["split"],
        "candidate_batches": [
            {
                "disease": int(item["disease"]),
                "positive_drugs": [int(v) for v in item["positive_drugs"]],
                "negative_drugs": [int(v) for v in item["negative_drugs"]],
            }
            for item in payload["candidate_batches"]
        ],
    }


def canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def candidate_hash(payload: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(candidate_hash_projection(payload))).hexdigest()


def batches_from_payload(payload: dict) -> List[CandidateBatch]:
    if payload.get("schema_version") != CANDIDATE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported candidate schema: {payload.get('schema_version')}")
    return [
        CandidateBatch(
            disease=int(item["disease"]),
            positive_drugs=[int(v) for v in item["positive_drugs"]],
            negative_drugs=[int(v) for v in item["negative_drugs"]],
        )
        for item in payload["candidate_batches"]
    ]


def read_candidate_file(path: Path | str) -> tuple[dict, List[CandidateBatch], str]:
    path = Path(path)
    with path.open() as f:
        payload = json.load(f)
    digest = candidate_hash(payload)
    return payload, batches_from_payload(payload), digest


def write_candidate_file(path: Path | str, payload: object) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = candidate_hash(payload)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return digest


def get_or_create_candidate_file(
    path: Path | str,
    seed: int,
    split_name: str,
    pos_edges: torch.Tensor,
    num_drugs: int,
    treatment_set: set[Tuple[int, int]],
) -> tuple[List[CandidateBatch], str, bool]:
    path = Path(path)
    if path.exists():
        payload, batches, digest = read_candidate_file(path)
        expected = {"schema_version": CANDIDATE_SCHEMA_VERSION, "seed": seed, "split": split_name}
        observed = {k: payload.get(k) for k in expected}
        if observed != expected:
            raise RuntimeError(f"Candidate artifact {path} is incompatible: {observed} != {expected}")
        if payload.get("sampling_protocol_version") != CANDIDATE_SAMPLING_PROTOCOL_VERSION:
            raise RuntimeError(f"Candidate artifact {path} has incompatible sampling protocol")
        return batches, digest, False

    seed_everything(seed)
    batches = sample_historical_candidates(pos_edges, num_drugs, treatment_set)
    payload = candidate_payload(seed, split_name, batches)
    write_candidate_file(path, payload)
    _, loaded_batches, digest = read_candidate_file(path)
    return loaded_batches, digest, True
