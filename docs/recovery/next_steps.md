# Next Steps

Use this exact sequence for the next phase. Do not claim historical results have been independently reproduced until the evaluation-only reconstruction has actually been run and compared.

1. Build a historical evaluation-only reconstruction.
2. Load the recovered HGT-only and full checkpoints without training.
3. Run repeated explicit evaluation seeds under the historical sampled protocol.
4. Determine whether archived metrics fall within the regenerated distribution.
5. Implement a corrected disease cold-start split and sampler.
6. Produce one fixed shared full-drug evaluation candidate set.
7. Add deterministic model, candidate, and Brownian seeds.
8. Retrain HGT-only, matched no-bridge, and full HGT-SDE under identical settings.
9. Report per-split and per-disease results with confidence intervals.
10. Use the corrected experiment as the basis for the extended paper and public BridgeRx implementation.

## Immediate bounded task

The next bounded task is an evaluation-only reconstruction script/notebook that loads recovered checkpoints from `research_archive/hgt_sde_full_backup.zip` without training and measures metric variability under explicitly recorded evaluation seeds. That task should not modify historical artifacts and should not be treated as a corrected benchmark rerun.

