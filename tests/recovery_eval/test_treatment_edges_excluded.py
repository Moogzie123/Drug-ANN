from pathlib import Path

from recovery_eval.artifact_loader import ExtractedArtifacts, TREATMENT_EDGE_TYPES, load_graph, verify_treatment_edges_excluded


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def test_treatment_edges_are_excluded_from_message_passing_graph():
    with ExtractedArtifacts(ZIP_PATH) as artifacts:
        graph = load_graph(artifacts.paths.graph)
        edge_types = verify_treatment_edges_excluded(graph)

    assert not (set(edge_types) & TREATMENT_EDGE_TYPES)
    assert ("drug", "targets", "gene") in edge_types
    assert ("gene", "rev_targets", "drug") in edge_types
    assert ("disease", "associates", "gene") in edge_types
    assert ("gene", "rev_associates", "disease") in edge_types
