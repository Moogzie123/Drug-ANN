# Stale Versus Verified Code

Status labels: verified, probable, conflicting, stale, missing, unknown.

## 1. Packaged `src/hgtsde` scaffold

- stale: `src/hgtsde/` appears to be an early packaged scaffold, not the implementation that produced the submitted results.
- stale: `src/hgtsde/config.py` defaults to hidden/out dimension `64`, two heads, `sde_steps = 8`, solver `reversible_heun`, `sde_dt = 0.1`, batch size `1`, and learning rate `3e-4`.
- conflicting: Submitted notebook lineages use hidden/latent dimension `128`, four heads, batch sizes `512` or `2048`, learning rate `5e-4`, and notebook-local model classes.
- stale: `checkpoints/best.pt` and `checkpoints/latest.pt` match the packaged scaffold family and are not submitted-result checkpoints.
- required treatment: Do not present `src/hgtsde/` as the historical implementation. It can become the public implementation only after deliberate correction, rerun, and validation.

## 2. HGT-only notebook lineage

- verified: Implementation location is `research_archive/final_colab_notebook.ipynb` cell `57d7df35`.
- verified: Configuration includes `HIDDEN_DIM = 128`, `NUM_LAYERS = 2`, `NUM_HEADS = 4`, `DROPOUT = 0.2`, `BATCH_SIZE = 512`, `LR = 5e-4`, `NEG_RATIO = 5`.
- verified: Recovered checkpoint is `research_archive/hgt_sde_full_backup.zip:results/hgt_only_best.pt`.
- verified: Recovered result is `research_archive/hgt_sde_full_backup.zip:results/hgt_only_cold_start.json`, reporting AUROC `0.7184`, AUPRC `0.071`.
- conflicting: Training negatives are sampled randomly across all diseases and are not filtered against known positives.

## 3. Original unmatched no-prior lineage

- verified: Implementation location is cell `9a79297e`.
- verified: Configuration includes `HIDDEN_DIM = 128`, `LATENT_DIM = 128`, two layers, four heads, dropout `0.2`, batch size `256`, learning rate `5e-4`, negative ratio `5`, `SDE_STEPS = 16`.
- verified: Recovered checkpoint is `research_archive/hgt_sde_full_backup.zip:checkpoints/hgt_sde_no_prior_best.pt`.
- verified: Recovered result is `research_archive/hgt_sde_full_backup.zip:results/hgt_sde_no_prior_cold_start.json`, reporting AUROC `0.733`, AUPRC `0.0709`.
- conflicting: This is not the submitted matched no-bridge run because the submitted comparison uses batch size `2048`, `SDE_STEPS = 32`, and AUROC/AUPRC `0.7133`/`0.0702`.

## 4. Matched no-bridge lineage

- verified: Implementation location is cell `4f587563`.
- verified: Configuration includes `HIDDEN_DIM = 128`, `LATENT_DIM = 128`, two layers, four heads, dropout `0.2`, batch size `2048`, learning rate `5e-4`, negative ratio `5`, `SDE_STEPS = 32`.
- verified: Notebook output reports matched no-bridge AUROC `0.7133`, AUPRC `0.0702`, MRR `0.0578`, Hits@1 `0.0179`, Hits@5 `0.0714`, Hits@10 `0.1310`, ECE `0.0196`.
- verified: These matched metrics are verified from notebook cell `4f587563` output, not from a recovered raw JSON or checkpoint.
- missing: Expected checkpoint `checkpoints/hgt_sde_no_prior_matched_fullconfig_best.pt` is not in the backup archive.
- missing: Expected raw result `results/hgt_sde_no_prior_matched_fullconfig_cold_start.json` is not in the backup archive.
- required treatment: Never substitute the original unmatched no-prior checkpoint for this entry.

## 5. Full HGT-SDE lineage

- verified: Implementation/training location is cell `e11aa190`.
- verified: Configuration includes `HIDDEN_DIM = 128`, `LATENT_DIM = 128`, two layers, four heads, dropout `0.2`, batch size `2048`, learning rate `5e-4`, negative ratio `5`, `SDE_STEPS = 32`.
- verified: Recovered checkpoint is `research_archive/hgt_sde_full_backup.zip:results/hgt_sde_best.pt`.
- verified: Recovered result is `research_archive/hgt_sde_full_backup.zip:results/hgt_sde_full_cold_start.json`, reporting AUROC `0.7315`, AUPRC `0.1245`.
- conflicting: Cell `e11aa190` contains the architecture and checkpoint writer but ends after interrupted execution and does not contain the final test block or JSON writer.
- probable: The recovered full checkpoint matches the claimed notebook parameterized architecture, but the Brownian bridge drift is algebraic and parameter-free, so the bridge term itself is not fingerprintable from checkpoint keys or tensor shapes. The historical result writer remains unresolved.
