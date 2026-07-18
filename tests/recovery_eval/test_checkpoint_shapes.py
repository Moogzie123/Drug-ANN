from pathlib import Path

from recovery_eval.artifact_loader import ExtractedArtifacts, assert_state_shapes_match, load_checkpoint, load_graph
from recovery_eval.notebook_models import build_full_hgt_sde, build_hgt_only


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def test_hgt_only_checkpoint_shapes_match_reconstructed_notebook_model():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        graph = load_graph(artifacts.paths.graph)
        model = build_hgt_only(graph)
        checkpoint = load_checkpoint(artifacts.paths.hgt_only_checkpoint)
        assert_state_shapes_match(model, checkpoint)
        assert len(checkpoint) == 49


def test_full_hgt_sde_checkpoint_shapes_match_reconstructed_notebook_model():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        graph = load_graph(artifacts.paths.graph)
        model = build_full_hgt_sde(graph)
        checkpoint = load_checkpoint(artifacts.paths.hgt_sde_full_checkpoint)
        assert_state_shapes_match(model, checkpoint)
        assert len(checkpoint) == 65
