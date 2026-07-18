from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from recovery_eval.artifact_loader import (
    ExtractedArtifacts,
    assert_state_shapes_match,
    load_checkpoint,
    load_graph,
    load_splits,
    sha256_archive_member,
    verify_split_integrity,
    verify_treatment_edges_excluded,
)
from recovery_eval.historical_candidates import (
    candidate_payload,
    flatten_candidates,
    sample_historical_candidates,
    seed_everything,
    treatment_pairs,
    write_candidate_file,
)
from recovery_eval.historical_metrics import compute_historical_metrics
from recovery_eval.notebook_models import build_full_hgt_sde, build_hgt_only, graph_sizes


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def dependency_versions() -> Dict[str, str | None]:
    versions: Dict[str, str | None] = {
        "python": platform.python_version(),
        "torch": getattr(torch, "__version__", None),
        "numpy": getattr(np, "__version__", None),
    }
    for name in ("torch_geometric", "torchsde", "sklearn"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", None)
        except Exception as exc:
            versions[name] = f"unavailable: {type(exc).__name__}: {exc}"
    return versions


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


@torch.no_grad()
def evaluate_hgt_only(model, graph, batches, device: torch.device) -> tuple[Dict[str, float], Dict[str, int]]:
    model.eval()
    graph = graph.to(device)
    model = model.to(device)
    x_dict = model.encode(graph)
    drug_ids, disease_ids, labels = flatten_candidates(batches)
    drugs = torch.tensor(drug_ids, dtype=torch.long, device=device)
    diseases = torch.tensor(disease_ids, dtype=torch.long, device=device)
    scores = model.score(x_dict["drug"][drugs], x_dict["disease"][diseases]).cpu().numpy()
    metrics = compute_historical_metrics(
        scores,
        np.array(labels, dtype=float),
        disease_ids,
        include_ece=False,
    )
    return metrics, {"candidate_pairs": len(labels), "positives": int(sum(labels)), "negatives": int(len(labels) - sum(labels))}


@torch.no_grad()
def evaluate_full_sde(model, graph, batches, device: torch.device) -> tuple[Dict[str, float], Dict[str, int]]:
    model.eval()
    graph = graph.to(device)
    model = model.to(device)
    x_dict = model.encode(graph)
    all_scores: List[float] = []
    all_labels: List[int] = []
    all_diseases: List[int] = []
    for batch in batches:
        drug_ids = batch.positive_drugs + batch.negative_drugs
        labels = [1] * len(batch.positive_drugs) + [0] * len(batch.negative_drugs)
        drugs = torch.tensor(drug_ids, dtype=torch.long, device=device)
        diseases = torch.full((len(drugs),), batch.disease, dtype=torch.long, device=device)
        logits, _, _, _ = model.score_pairs(x_dict, drugs, diseases, train_mode=False)
        all_scores.extend(logits.cpu().numpy().tolist())
        all_labels.extend(labels)
        all_diseases.extend([batch.disease] * len(drug_ids))

    metrics = compute_historical_metrics(
        np.array(all_scores),
        np.array(all_labels, dtype=float),
        all_diseases,
        include_ece=True,
    )
    return metrics, {"candidate_pairs": len(all_labels), "positives": int(sum(all_labels)), "negatives": int(len(all_labels) - sum(all_labels))}


def load_model(model_name: str, graph, paths, device: torch.device):
    if model_name == "hgt_only":
        model = build_hgt_only(graph)
        checkpoint_member = "results/hgt_only_best.pt"
        checkpoint_path = paths.hgt_only_checkpoint
    elif model_name == "hgt_sde_full":
        model = build_full_hgt_sde(graph)
        checkpoint_member = "results/hgt_sde_best.pt"
        checkpoint_path = paths.hgt_sde_full_checkpoint
    else:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint = load_checkpoint(checkpoint_path)
    assert_state_shapes_match(model, checkpoint)
    model.load_state_dict(checkpoint)
    return model.to(device), checkpoint_member


def run_one(model_name: str, seed: int, split_name: str, output_dir: Path, device: torch.device) -> Dict[str, object]:
    seed_everything(seed)
    started = time.time()
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        paths = artifacts.paths
        graph = load_graph(paths.graph)
        splits = load_splits(paths)
        split_report = verify_split_integrity(splits)
        edge_types = verify_treatment_edges_excluded(graph)
        treatment_set = treatment_pairs(splits["train"], splits["validation"], splits["test"])
        split_edges = splits[split_name]
        sizes = graph_sizes(graph)
        batches = sample_historical_candidates(split_edges, sizes.num_drugs, treatment_set)

        candidate_doc = candidate_payload(model_name, seed, split_name, batches)
        candidate_path = output_dir / f"{model_name}_seed{seed}_{split_name}_candidates.json"
        candidate_digest = write_candidate_file(candidate_path, candidate_doc)

        model, checkpoint_member = load_model(model_name, graph, paths, device)
        if model_name == "hgt_only":
            metrics, counts = evaluate_hgt_only(model, graph, batches, device)
        else:
            metrics, counts = evaluate_full_sde(model, graph, batches, device)

    elapsed = time.time() - started
    result = {
        "schema_version": 1,
        "model_name": model_name,
        "seed": seed,
        "split": split_name,
        "commit_sha": git_commit(),
        "archive_path": str(ZIP_PATH),
        "checkpoint_member": checkpoint_member,
        "checkpoint_sha256": sha256_archive_member(ZIP_PATH, checkpoint_member),
        "candidate_path": str(candidate_path),
        "candidate_hash": candidate_digest,
        "metrics": metrics,
        "counts": counts,
        "runtime_seconds": round(elapsed, 3),
        "device": str(device),
        "dependency_versions": dependency_versions(),
        "split_integrity": split_report,
        "message_passing_edge_types": [list(edge_type) for edge_type in edge_types],
        "methodology_notice": "Historical sampled evaluation reconstruction; original RNG state is unknown and exact reproduction is not claimed.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{model_name}_seed{seed}_{split_name}_metrics.json"
    with result_path.open("w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    result["result_path"] = str(result_path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run historical HGT/HGT-SDE evaluation-only reconstruction.")
    p.add_argument("--models", nargs="+", default=["hgt_only", "hgt_sde_full"], choices=["hgt_only", "hgt_sde_full"])
    p.add_argument("--seeds", nargs="+", type=int, required=True, help="Explicit evaluation seeds.")
    p.add_argument("--split", default="test", choices=["validation", "test"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-dir", default="recovery_outputs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    summaries = []
    for seed in args.seeds:
        for model_name in args.models:
            summaries.append(run_one(model_name, seed, args.split, output_dir, device))
    print(json.dumps({"runs": summaries}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
