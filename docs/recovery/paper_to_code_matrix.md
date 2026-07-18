# Paper-to-Code Matrix

Status labels: verified, probable, conflicting, stale, missing, unknown.

| Claim | Paper/supplement location | Notebook cell or source path | Supporting artifact | Status | Contradiction or missing evidence |
|---|---|---|---|---|---|
| Treatment-edge exclusion from message passing | `research_archive/neurips_submission_2026.pdf`; `research_archive/supplementary_material_clean.zip` | `research_archive/final_colab_notebook.ipynb` cell `bcf812ee` | `research_archive/hgt_sde_full_backup.zip:data/processed/hetionet_hgt_graph.pt` | verified | Clean graph is archived; root tracked data path is not present outside ZIP. |
| Disease-level positive-treatment holdout | paper/supplement cold-start description | cell `7d97ea21` | ZIP split members `data/splits/train_edges.pt`, `val_edges.pt`, `test_edges.pt`, `treatment_edges.pt` | verified | Positive edge disease overlap is zero, but negative training labels still include held-out diseases. |
| HGT-only architecture | paper/supplement HGT baseline | cell `57d7df35` | ZIP member `results/hgt_only_best.pt`; result `results/hgt_only_cold_start.json` | verified | Implemented in notebook, not packaged `src/hgtsde`. |
| Disease-conditioned initial latent state | paper HGT-SDE method | cells `e11aa190`, `4f587563`, `9a79297e` | full checkpoint `results/hgt_sde_best.pt` | verified | Applies to SDE notebook lineages. |
| Drug-conditioned terminal anchor | paper HGT-SDE method | cells `e11aa190`, `4f587563` | full checkpoint `results/hgt_sde_best.pt` | verified | Original no-prior/full distinction must be read from cell code, not checkpoint names alone. |
| Pair-context representation | paper HGT-SDE method | cells `e11aa190`, `4f587563`, `9a79297e` | full and no-prior checkpoint tensor shapes | verified | Packaged `src/hgtsde` link MLP is a simpler scaffold and does not match submitted implementation. |
| Learned neural drift | paper HGT-SDE method | cells `e11aa190`, `4f587563`, `9a79297e` | full/no-prior checkpoint SDE tensors | verified | None. |
| Learned diffusion | paper HGT-SDE method | cells `e11aa190`, `4f587563`, `9a79297e` | full/no-prior checkpoint SDE tensors | verified | None. |
| Brownian-bridge drift | paper full HGT-SDE method | cell `e11aa190`; absent by design in `4f587563` | full checkpoint `results/hgt_sde_best.pt` | verified/unknown | Cell `e11aa190` verifies application of the algebraic, parameter-free Brownian bridge drift. The recovered full checkpoint is architecturally compatible with that cell, but the bridge term itself is not fingerprintable from checkpoint keys or tensor shapes alone. |
| Endpoint regularization | paper/supplement objective | cell `e11aa190` | full checkpoint/result | probable | Exact contribution cannot be independently reproduced without training state. |
| Path-energy regularization | paper/supplement objective | cell `e11aa190` | full checkpoint/result | probable | Exact contribution cannot be independently reproduced without training state. |
| Batch sizes | submitted results manifest/paper table | cells `57d7df35`, `9a79297e`, `e11aa190`, `4f587563` | notebook source | verified | HGT-only `512`; original unmatched no-prior `256`; full and matched no-bridge `2048`. |
| `SDE_STEPS` configuration | paper/supplement says 32 for submitted SDE runs | cells `e11aa190`, `4f587563` | notebook source | verified | Original unmatched no-prior uses `16`; full and matched no-bridge use `32`. |
| Negative sampling | supplement/evaluation description | cells `57d7df35`, `9a79297e`, `e11aa190`, `4f587563` | notebook source | conflicting | Held-out test diseases are sampled as negative training labels; SDE filtering reads test positives; HGT-only does not filter known positives during training. |
| Trajectory sample count | paper/supplement says 10 trajectories | complete notebook | notebook source | conflicting | No 10-trajectory averaging loop exists; SDE evaluation uses one stochastic trajectory per pair/batch. |
| Checkpoint selection | supplement training description | cells `57d7df35`, `9a79297e`, `e11aa190`, `4f587563` | notebook source | verified | Checkpoints selected by validation AUROC while AUPRC is the main reported improvement. |
| AUROC/AUPRC | paper results table; `submitted_results.yaml` | cells `57d7df35`, `4f587563`, `9eeb52a3`, `1f41e5c1` | result JSONs and notebook outputs | verified/conflicting | Full and HGT-only archived; submitted matched no-bridge appears only as notebook output, not recovered raw JSON/checkpoint. |
| MRR/Hits@K | paper/supplement metrics | cells `57d7df35`, `9a79297e`, `e11aa190`, `4f587563` | result JSONs | verified | These are custom sampled per-disease retrieval metrics, not standard filtered KG ranking metrics. |
| ECE | paper/supplement metrics | SDE evaluation cells | result JSONs and notebook output | conflicting | Original unmatched no-prior archived JSON reports ECE `0.0198`; submitted matched no-bridge notebook output reports ECE `0.0196`; paper/supplement no-bridge ECE may derive from the older run, but that is unresolved inference. |
| Matched no-bridge comparison | paper/submitted table | cells `4f587563`, `9eeb52a3` | notebook output only | conflicting | Implementation/output survive with AUROC `0.7133`, AUPRC `0.0702`, MRR `0.0578`, Hits@1 `0.0179`, Hits@5 `0.0714`, Hits@10 `0.1310`, ECE `0.0196`; checkpoint and raw JSON are missing from archive. |

## Required explicit caveats

- verified: No 10-trajectory Monte Carlo averaging loop exists in `research_archive/final_colab_notebook.ipynb`.
- verified: `SDE_STEPS = 32` creates 33 requested states with `torch.linspace(0, 1, SDE_STEPS + 1)`.
- unknown: Internal `torchsde` Euler solver steps are unknown because `torchsde.sdeint(..., method='euler')` is called without `dt`, the notebook environment version is not pinned, and local `torchsde` is unavailable.
- conflicting: The full JSON writer for `results/hgt_sde_full_cold_start.json` is not present in cell `e11aa190`.
- missing: Matched no-bridge checkpoint and raw JSON are missing.
- verified/unknown: The full checkpoint confirms shared parameterized architecture, not the parameter-free Brownian bridge term itself.
