# Historical Evaluation Reconstruction

This package reconstructs the HGT-only and full HGT-SDE evaluators from
`research_archive/final_colab_notebook.ipynb` for evaluation-only forensic work.
It intentionally does not import or reuse the stale `src/hgtsde` scaffold.

## Scope

- Loads artifacts from `research_archive/hgt_sde_full_backup.zip`.
- Extracts required ZIP members only into a temporary directory.
- Loads recovered checkpoints `results/hgt_only_best.pt` and `results/hgt_sde_best.pt`.
- Verifies split shapes, held-out disease count, positive train/test disease overlap, treatment-edge exclusion, and checkpoint tensor shapes before evaluation.
- Recreates the historical sampled evaluation protocol: per-disease positives plus up to 50 independently sampled known-positive-filtered negatives per positive.
- Records explicit evaluation seeds, sampled candidates, candidate hashes, checkpoint hashes, dependency versions, runtime, device, and metrics.

## Non-goals

- No training.
- No corrected benchmark.
- No matched no-bridge implementation.
- No claim that unknown original RNG states are recovered.

## Example

```bash
python -m recovery_eval.evaluate --models hgt_only hgt_sde_full --seeds 1 2 3 --device cpu --resume
python -m recovery_eval.aggregate --input-dir recovery_outputs
```

Generated files are written under `recovery_outputs/`, which is ignored by Git.

For local recovery-development tests:

```bash
python -m pip install -r requirements-recovery-dev.txt
python -m pytest tests/recovery_eval -q
```
