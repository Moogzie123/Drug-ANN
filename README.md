# HGT-SDE

HGT-SDE is a heterogeneous graph neural model for drug repurposing that combines:

- A 2-layer HGT encoder (`hidden_dim=64`, `heads=2` by default).
- A Neural SDE latent dynamics module conditioned on drug embeddings.
- A Schrödinger Bridge-inspired objective via drift matching and latent trajectory regularization.
- Link prediction over heterogeneous biomedical relations.

## Repository Structure

- `src/hgtsde/config.py`: training/model/data configuration dataclasses.
- `src/hgtsde/models/`: HGT encoder, Neural SDE, and full model wiring.
- `src/hgtsde/data/`: custom RepoDB and Hetionet download/preprocess loaders.
- `src/hgtsde/train/`: losses and training loop with AMP, clipping, and resume.
- `src/hgtsde/eval/`: basic evaluation metrics.
- `src/hgtsde/checkpointing/`: checkpoint manager with optional Google Drive sync.
- `scripts/download_data.py`: fetch and preprocess RepoDB/Hetionet.
- `scripts/train.py`: training entrypoint.
- `smoke_test.py`: synthetic one-pass forward/backward verification.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

This project uses custom loaders (not built-in PyG datasets).

```bash
python scripts/download_data.py --dataset repodb --raw-dir data/raw --processed-dir data/processed
python scripts/download_data.py --dataset hetionet --raw-dir data/raw --processed-dir data/processed
```

## Training

```bash
python scripts/train.py --dataset synthetic --epochs 2
```

Solver behavior:

- Tries `reversible_heun` for SDE integration.
- Falls back to `srk` if unavailable in installed `torchsde`.

## Smoke Test

```bash
python smoke_test.py
```

Expected output:

`SMOKE TEST PASSED`
