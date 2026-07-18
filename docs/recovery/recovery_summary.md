# HGT-SDE Recovery Summary

Status labels: verified, probable, conflicting, stale, missing, unknown.

## Audited state

- Commit: `e8374c38008044feae18eb6f973956581d06c8ae`
- Branch: `recovery/hgt-sde-verification`
- Complete notebook: `research_archive/final_colab_notebook.ipynb`
- Notebook SHA-256: `6201f7af81fbd4a94ca0763f18f41924030b5c8e1de803eebcb6a054f90a348e`
- Backup archive: `research_archive/hgt_sde_full_backup.zip`
- Backup archive commit: `7fc4737`

## Summary conclusions

- verified: Historical HGT-only and full HGT-SDE checkpoints/results were recovered in `research_archive/hgt_sde_full_backup.zip`.
- verified: The recovered full checkpoint shape is architecturally compatible with the complete notebook full-model cell `e11aa190`: 128-dimensional HGT/SDE latent space, two HGT layers, four heads, endpoint heads, context MLP, learned neural drift, learned diffusion, and scorer parameterization.
- verified: Cell `e11aa190` verifies application of the Brownian bridge drift in the full model.
- unknown: The Brownian bridge drift is an algebraic, parameter-free term. It is not fingerprintable from checkpoint keys or tensor shapes alone, so a shape-matched no-bridge checkpoint could not be distinguished from the full bridge checkpoint using parameters only.
- conflicting: The full checkpoint/result pair exists, but cell `e11aa190` ends after an interrupted training execution and does not contain the final test block or JSON writer for `results/hgt_sde_full_cold_start.json`.
- verified: The original unmatched no-prior checkpoint/result exist as `checkpoints/hgt_sde_no_prior_best.pt` and `results/hgt_sde_no_prior_cold_start.json`.
- conflicting: The original unmatched no-prior result is not the submitted matched no-bridge experiment. Its archived metrics are AUROC `0.733`, AUPRC `0.0709`, ECE `0.0198`; the submitted matched comparison notebook output uses AUROC `0.7133`, AUPRC `0.0702`, MRR `0.0578`, Hits@1 `0.0179`, Hits@5 `0.0714`, Hits@10 `0.1310`, ECE `0.0196`.
- verified: The matched no-bridge implementation and notebook output survive in cell `4f587563`; these matched metrics are verified from notebook output, not from a recovered raw JSON or checkpoint.
- unknown: If the paper/supplement reports no-bridge ECE `0.0198`, that value may derive from the older unmatched no-prior run, but this remains an unresolved inference rather than a verified conclusion.
- missing: The matched no-bridge checkpoint `checkpoints/hgt_sde_no_prior_matched_fullconfig_best.pt` and raw JSON `results/hgt_sde_no_prior_matched_fullconfig_cold_start.json` were not found in the committed backup archive.
- verified: The historical table has not yet been independently regenerated from recovered checkpoints.
- probable: The historical evaluation should be treated as a proof-of-concept because evaluation candidates, Brownian paths, model seeds, and some result writers are not fully recoverable.
- verified: A corrected cold-start benchmark and full rerun are required before using these experiments as the basis for an extended paper or clean public BridgeRx repository.

## Stable notebook cell IDs

- Treatment-edge removal: `bcf812ee`
- Disease holdout split: `7d97ea21`
- Original unmatched no-prior: `9a79297e`
- Full HGT-SDE: `e11aa190`
- Matched no-bridge: `4f587563`
- Final comparison: `9eeb52a3`
- Backup export: `4f70f013`
- Result audit: `1f41e5c1`
- HGT-only: `57d7df35`
