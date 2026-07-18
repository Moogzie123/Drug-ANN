from pathlib import Path

from recovery_eval.artifact_loader import ExtractedArtifacts, load_graph, load_splits
from recovery_eval.historical_candidates import (
    candidate_hash,
    candidate_payload,
    sample_historical_candidates,
    seed_everything,
    treatment_pairs,
)
from recovery_eval.notebook_models import graph_sizes


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def test_candidate_sampling_is_reproducible_for_explicit_seed():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        graph = load_graph(artifacts.paths.graph)
        splits = load_splits(artifacts.paths)
        treatment_set = treatment_pairs(splits["train"], splits["validation"], splits["test"])
        num_drugs = graph_sizes(graph).num_drugs

        seed_everything(123)
        first = sample_historical_candidates(splits["test"], num_drugs, treatment_set)
        seed_everything(123)
        second = sample_historical_candidates(splits["test"], num_drugs, treatment_set)
        seed_everything(124)
        third = sample_historical_candidates(splits["test"], num_drugs, treatment_set)

    assert first == second
    assert candidate_hash(candidate_payload("hgt_only", 123, "test", first)) == candidate_hash(
        candidate_payload("hgt_only", 123, "test", second)
    )
    assert first != third
