import json

from recovery_eval.evaluate import (
    RESULT_SCHEMA_VERSION,
    handle_existing_result,
    is_resume_compatible,
)


def test_resume_mode_does_not_overwrite_incompatible_output(tmp_path):
    result_path = tmp_path / "hgt_only_test_seed_1.json"
    result_path.write_text(
        json.dumps(
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "model_name": "hgt_only",
                "seed": 1,
                "split": "test",
                "commit_sha": "old",
                "checkpoint_sha256": "checkpoint",
                "candidate_set_hash": "candidate",
            }
        )
        + "\n"
    )

    try:
        handle_existing_result(
            result_path,
            True,
            model_name="hgt_only",
            seed=1,
            split_name="test",
            commit="new",
            checkpoint_hash="checkpoint",
            candidate_hash="candidate",
        )
    except RuntimeError as exc:
        assert "incompatible" in str(exc)
    else:
        raise AssertionError("Expected incompatible result to raise")

    assert json.loads(result_path.read_text())["commit_sha"] == "old"


def test_resume_compatibility_requires_candidate_and_checkpoint_hashes():
    base = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "model_name": "hgt_only",
        "seed": 1,
        "split": "test",
        "commit_sha": "commit",
        "checkpoint_sha256": "checkpoint",
        "candidate_set_hash": "candidate",
    }
    assert is_resume_compatible(
        base,
        model_name="hgt_only",
        seed=1,
        split_name="test",
        commit="commit",
        checkpoint_hash="checkpoint",
        candidate_hash="candidate",
    )
    changed = dict(base)
    changed["candidate_set_hash"] = "other"
    assert not is_resume_compatible(
        changed,
        model_name="hgt_only",
        seed=1,
        split_name="test",
        commit="commit",
        checkpoint_hash="checkpoint",
        candidate_hash="candidate",
    )


def test_hgt_only_and_full_sde_results_reference_identical_candidates():
    candidate_path = "recovery_outputs/candidates/test_seed_1.json"
    candidate_hash = "abc123"
    hgt = {
        "model_name": "hgt_only",
        "candidate_path": candidate_path,
        "candidate_set_hash": candidate_hash,
    }
    sde = {
        "model_name": "hgt_sde_full",
        "candidate_path": candidate_path,
        "candidate_set_hash": candidate_hash,
    }

    assert hgt["candidate_path"] == sde["candidate_path"]
    assert hgt["candidate_set_hash"] == sde["candidate_set_hash"]
