# HGT-SDE Recovery Instructions

## Current objective

Recover and verify the exact implementation that produced the submitted
NeurIPS 2026 HGT-SDE results.

This phase is forensic recovery and reproducibility work. It is not a redesign,
optimization, framework expansion, or cleanup project.

## Ground-truth submitted results

HGT-only:
- AUROC: 0.7184
- AUPRC: 0.0710

HGT-SDE without bridge prior:
- AUROC: 0.7133
- AUPRC: 0.0702
- Batch size: 2048
- SDE integration steps: 32
- Trajectory samples per pair: 10

HGT-SDE full:
- AUROC: 0.7315
- AUPRC: 0.1245
- Batch size: 2048
- SDE integration steps: 32
- Trajectory samples per pair: 10

These metrics are evidence to trace, not targets to force through code changes.

## Verified dataset facts

- 1,552 drug nodes
- 137 disease nodes
- 20,945 gene nodes
- 1,145 supervised drug-disease treatment labels
- 781 training treatment labels
- 196 validation treatment labels
- 168 test treatment labels
- 18 held-out test diseases
- Zero train/test disease overlap for treatment labels

## Scientific invariants

1. Drug-disease treatment edges must never enter HGT message passing.
2. Reverse treatment edges must also be excluded from message passing.
3. Held-out test diseases must receive zero training treatment-label supervision.
4. Non-treatment biological context for held-out diseases may be retained.
5. Known positives across train, validation, and test must be excluded from
   negative sampling.
6. The full and no-bridge SDE comparison must use matched SDE-specific settings.
7. The only intended architectural difference in that comparison is removal of
   the Brownian-bridge drift term.
8. The intended model uses disease-conditioned initial latent states,
   drug-conditioned terminal anchors, and pair-conditioned stochastic dynamics.
9. HGT-SDE is Brownian-bridge-regularized and Schrodinger-bridge-inspired. It is
   not a full Schrodinger Bridge solver.
10. Every verified experiment must eventually record the dataset version, split
    seed, model seed, configuration hash, commit SHA, and checkpoint hash.

## Repository warning

The repository contains multiple generations of the model:

- `src/hgtsde/` appears to be an early scaffold.
- `Untitled1.ipynb` contains several experimental generations.
- Some notebook cells and configurations are stale.
- Do not assume the newest-looking or cleanest implementation produced the
  submitted results.

## Rules for the recovery phase

- Do not delete, rename, or rewrite existing experiment files.
- Do not refactor model code until the artifact audit is complete.
- Do not run long training jobs.
- Do not claim that a result has been reproduced unless the metric was generated
  from an identified checkpoint or a completed verified run.
- Clearly label facts, inferences, and unknowns.
- Cite exact file paths, notebook cell IDs, checkpoint names, and output files.
- Make changes only on the recovery branch.
- Prefer documentation-only commits during the initial audit.

## Initial deliverables

Create:

- `docs/recovery/artifact_inventory.md`
- `docs/recovery/paper_to_code_matrix.md`
- `docs/recovery/stale_vs_verified_code.md`
- `docs/recovery/blocking_unknowns.md`
- `docs/recovery/final_run_manifest.yaml`
