# Pretrained Weights Directory

Model checkpoints (`*.pth`, `*.pt`) are excluded from git history via `.gitignore`.

## Generating Weights Locally

Run self-supervised `QRS-Gated DAE v2` pretraining strictly on the `TrainVal` split:

```bash
python scripts/pretrain_morphology_dae_v2.py
```

This creates the following files in `$ECG_WEIGHTS_DIR` (defaults to `./weights`):
- `morphology_dae_qrs_gate_v2_best.pth`
- `morphology_dae_qrs_gate_v2_config.json` (reference copy also tracked in [`configs/morphology_dae_qrs_gate_v2_config.json`](../configs/morphology_dae_qrs_gate_v2_config.json))

Downstream training (`scripts/train_atten_film_1DAE_v4_3.py`) verifies DAE configuration alignment and enforces SHA256 weight integrity across folds and ablations.

> If pretrained weights are released separately via GitHub Releases or Zenodo, place them in this folder (or set `export ECG_WEIGHTS_DIR=/path/to/weights`) and verify their SHA256 checksums before running inference.
