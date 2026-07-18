"""Historical HGT-SDE evaluation reconstruction.

This package intentionally avoids importing the stale ``src/hgtsde`` scaffold.
It reconstructs the notebook-local HGT-only and full HGT-SDE evaluators from
``research_archive/final_colab_notebook.ipynb`` for evaluation-only audits.
"""

__all__ = [
    "artifact_loader",
    "historical_candidates",
    "historical_metrics",
    "notebook_models",
]
