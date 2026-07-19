# Colab Historical Evaluation Guide

This guide runs the historical evaluation reconstruction only. It does not train,
implement the corrected benchmark, or modify historical artifacts.

## Checkout

```bash
git clone https://github.com/Moogzie123/Drug-ANN.git
cd Drug-ANN
git checkout recovery/historical-evaluator
```

## Install Missing Dependencies

Use the notebook/runtime packages when already available. Install only missing
dependencies needed for the historical evaluator and tests:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-recovery-dev.txt
```

## Verify CUDA

```bash
python - <<'PY'
import torch
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device_name:", torch.cuda.get_device_name(0))
PY
```

## Run Tests

```bash
python -m compileall recovery_eval tests/recovery_eval
python -m pytest tests/recovery_eval -q
```

## Run HGT-Only Seeds

```bash
python -m recovery_eval.evaluate \
  --models hgt_only \
  --seeds 1 2 3 4 5 \
  --device cuda \
  --resume
```

## Run Full HGT-SDE Seeds

```bash
python -m recovery_eval.evaluate \
  --models hgt_sde_full \
  --seeds 1 2 3 4 5 \
  --device cuda \
  --resume
```

## Aggregate Results

```bash
python -m recovery_eval.aggregate --input-dir recovery_outputs --output recovery_outputs/aggregate_summary.json
```

## Preserve Outputs

Download or copy the ignored `recovery_outputs/` directory after runs complete.
It contains shared candidate artifacts under `recovery_outputs/candidates/` and
per-model result JSONs under `recovery_outputs/results/`.
