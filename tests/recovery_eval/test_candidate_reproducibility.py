from pathlib import Path

from recovery_eval.artifact_loader import ExtractedArtifacts, load_graph, load_splits
from recovery_eval.historical_candidates import (
    CandidateBatch,
    batches_from_payload,
    candidate_hash,
    candidate_payload,
    read_candidate_file,
    sample_historical_candidates,
    seed_everything,
    treatment_pairs,
    write_candidate_file,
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
    assert candidate_hash(candidate_payload(123, "test", first)) == candidate_hash(
        candidate_payload(123, "test", second)
    )
    assert first != third


def test_candidate_hash_is_model_independent_for_same_seed_and_split():
    batches = [CandidateBatch(disease=7, positive_drugs=[1, 2], negative_drugs=[3, 4, 5])]
    payload = candidate_payload(123, "test", batches)
    hgt_result = {"model_name": "hgt_only", "candidate_set_hash": candidate_hash(payload)}
    sde_result = {"model_name": "hgt_sde_full", "candidate_set_hash": candidate_hash(payload)}

    assert hgt_result["candidate_set_hash"] == sde_result["candidate_set_hash"]


def test_candidate_hash_ignores_non_hash_metadata():
    batches = [CandidateBatch(disease=7, positive_drugs=[1], negative_drugs=[2, 3])]
    payload = candidate_payload(123, "test", batches)
    changed = dict(payload)
    changed["model_name"] = "hgt_only"
    changed["sampling_protocol"] = "extra descriptive text should not affect hash"
    changed["schema_version"] = 999

    assert candidate_hash(payload) == candidate_hash(changed)


def test_saved_candidate_artifact_reloads_without_mutation(tmp_path):
    batches = [CandidateBatch(disease=9, positive_drugs=[1, 4], negative_drugs=[2, 3])]
    payload = candidate_payload(456, "validation", batches)
    path = tmp_path / "validation_seed_456.json"
    digest = write_candidate_file(path, payload)
    loaded_payload, loaded_batches, loaded_digest = read_candidate_file(path)

    assert loaded_payload == payload
    assert loaded_batches == batches
    assert loaded_digest == digest
    assert batches_from_payload(loaded_payload) == batches


def test_different_seeds_produce_different_candidate_hashes_where_sampling_permits():
    batches = [CandidateBatch(disease=7, positive_drugs=[1], negative_drugs=[2, 3])]
    assert candidate_hash(candidate_payload(1, "test", batches)) != candidate_hash(
        candidate_payload(2, "test", batches)
    )
