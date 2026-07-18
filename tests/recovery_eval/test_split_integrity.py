from pathlib import Path

from recovery_eval.artifact_loader import ExtractedArtifacts, load_splits, verify_split_integrity


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def test_recovered_split_integrity():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        report = verify_split_integrity(load_splits(artifacts.paths))

    assert report["train_shape"] == [2, 781]
    assert report["validation_shape"] == [2, 196]
    assert report["test_shape"] == [2, 168]
    assert report["treatment_shape"] == [2, 1145]
    assert report["held_out_test_diseases"] == 18
    assert report["train_test_disease_overlap"] == 0
