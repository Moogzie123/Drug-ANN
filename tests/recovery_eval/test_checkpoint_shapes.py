from pathlib import Path

import torch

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


@torch.no_grad()
def test_full_hgt_sde_tiny_logits_smoke():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        graph = load_graph(artifacts.paths.graph)
        model = build_full_hgt_sde(graph)
        checkpoint = load_checkpoint(artifacts.paths.hgt_sde_full_checkpoint)
        model.load_state_dict(checkpoint)
        model.eval()
        x_dict = {
            "drug": model.drug_emb.weight,
            "disease": model.disease_emb.weight,
            "gene": model.gene_emb.weight,
        }
        drug_idx = torch.tensor([0, 1, 2], dtype=torch.long)
        disease_idx = torch.tensor([0, 0, 0], dtype=torch.long)
        logits, _, _, trajectory = model.score_pairs(x_dict, drug_idx, disease_idx, train_mode=False)

    assert tuple(logits.shape) == (3,)
    assert tuple(trajectory.shape[:2]) == (33, 3)
    assert torch.isfinite(logits).all()
