# Methodological Limitations

These limitations describe the historical recovered runs. They do not by themselves invalidate the HGT-SDE architecture. They do limit what can be claimed about the archived metrics and how strongly the historical benchmark supports model-comparison conclusions.

| Limitation | Classification | Status | What it affects | What it does not affect |
|---|---|---|---|---|
| Held-out test diseases are sampled as negative training labels. | benchmark-validity limitation | verified | The historical disease cold-start protocol does not provide zero treatment-label supervision for held-out diseases. | Does not show that the architecture cannot be evaluated under a corrected split. |
| SDE negative filtering reads train, validation, and test positives. | benchmark-validity limitation | verified | SDE training samplers access test positives when building `treatment_set`. | Does not by itself change recovered checkpoint fingerprints. |
| HGT-only and SDE negative samplers differ. | model-comparison limitation | verified | Baseline and SDE variants are not trained under identical negative-sampling semantics. | Does not prove the full model improvement is impossible under matched samplers. |
| HGT-only negatives are not filtered against known positives. | model-comparison limitation | verified | HGT-only may train on false negatives, unlike SDE variants. | Does not affect the existence of the recovered HGT-only checkpoint. |
| Evaluation candidate negatives are random, independently sampled, and unsaved. | historical reproducibility limitation | verified | Exact four-decimal metric regeneration may be impossible. | Does not block evaluation-only distributional reconstruction. |
| Brownian paths are not fixed. | historical reproducibility limitation | verified | Stochastic SDE evaluation can vary even with a fixed checkpoint. | Does not affect static checkpoint architecture verification. |
| No 10-trajectory Monte Carlo averaging exists. | reporting/terminology limitation | verified | Paper/supplement trajectory-sample claims are not supported by the complete notebook. | Does not imply the one-trajectory implementation is nonfunctional. |
| Exact model-training seeds are not recoverable. | historical reproducibility limitation | unknown | Exact training reruns cannot be asserted from seed `42` in earlier cells. | Does not block documenting known split seed and checkpoint hashes. |
| MRR and Hits@K use a custom sampled per-disease retrieval definition. | reporting/terminology limitation | verified | These metrics should not be described as standard filtered KG ranking metrics. | Does not prevent reporting them when clearly named. |
| ECE is measured under a sampled candidate-prevalence protocol. | reporting/terminology limitation | probable | Calibration values depend on sampled candidate construction. | Does not prevent using ECE as a historical diagnostic. |
| Checkpoints are selected by validation AUROC although AUPRC is the primary reported improvement. | model-comparison limitation | verified | Model selection is not optimized for the main reported improvement metric. | Does not invalidate the archived AUROC-selected checkpoints as historical artifacts. |
| Exact internal `torchsde` Euler step count is unknown. | historical reproducibility limitation | unknown | Solver-internal step count cannot be documented from `SDE_STEPS` alone. | Does not affect the verified fact that `SDE_STEPS = 32` creates 33 requested states. |
| Exact four-decimal evaluation reproduction may be impossible without original RNG states and candidate sets. | historical reproducibility limitation | probable | Exact historical metric regeneration may fail even with recovered checkpoints. | Does not block a repeated-seed historical evaluation audit. |

## Required corrected benchmark implications

- Use a disease cold-start split where held-out test diseases receive no treatment-label supervision, positive or negative, during training.
- Use identical negative-sampling semantics for HGT-only, matched no-bridge, and full HGT-SDE.
- Persist one fixed shared candidate set for evaluation.
- Persist model seeds, candidate seeds, Brownian seeds, and configuration hashes.
- Report custom sampled retrieval metrics using precise names, and separate them from standard filtered KG ranking metrics.

