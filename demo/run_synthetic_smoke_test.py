#!/usr/bin/env python3
"""
Synthetic Zero-MIMIC Smoke Test for Pre-Hospital Multimodal ECG (v4.3)
======================================================================
Verifies the full v4.3 forward pipeline using purely synthetic 12-lead ECG
waveforms satisfying exact Einthoven/Goldberger physics and synthetic
ambulance vitals—requiring ZERO PhysioNet / MIMIC-IV patient data.

Usage:
    python demo/run_synthetic_smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def generate_synthetic_12lead_ecg(
    batch_size: int = 2,
    seq_len: int = 5000,
    fs: float = 500.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic 10-second 12-lead ECG waveforms in native MIMIC-IV lead order:
        [I, II, III, aVR, aVF, aVL, V1, V2, V3, V4, V5, V6]
    satisfying exact Einthoven & Goldberger algebraic relationships.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(seq_len, dtype=np.float32) / fs
    ecg = np.zeros((batch_size, 12, seq_len), dtype=np.float32)

    for b in range(batch_size):
        hr_bpm = float(rng.uniform(68.0, 96.0))
        rr_sec = 60.0 / hr_bpm
        beat_times = np.arange(0.4, seq_len / fs - 0.3, rr_sec)

        def gaussian_train(centers, width, amp):
            sig = np.zeros_like(t)
            for c in centers:
                sig += amp * np.exp(-0.5 * ((t - c) / width) ** 2)
            return sig

        # Independent limb leads I and II
        lead_i = (
            gaussian_train(beat_times - 0.16, 0.025, 0.08)
            + gaussian_train(beat_times, 0.015, 0.65)
            + gaussian_train(beat_times + 0.24, 0.045, 0.18)
        )
        lead_ii = (
            gaussian_train(beat_times - 0.16, 0.025, 0.12)
            + gaussian_train(beat_times, 0.015, 1.05)
            + gaussian_train(beat_times + 0.24, 0.045, 0.28)
        )

        # Add mild synthetic baseline drift + 60 Hz powerline noise on independent limb leads
        # BEFORE deriving III/aVR/aVF/aVL so Einthoven & Goldberger laws hold to machine precision
        drift_i = 0.06 * np.sin(2.0 * np.pi * 0.25 * t) + 0.015 * np.sin(2.0 * np.pi * 60.0 * t)
        drift_ii = 0.08 * np.sin(2.0 * np.pi * 0.25 * t + 0.4) + 0.02 * np.sin(2.0 * np.pi * 60.0 * t)
        lead_i = lead_i + drift_i + rng.normal(0.0, 0.01, size=seq_len).astype(np.float32)
        lead_ii = lead_ii + drift_ii + rng.normal(0.0, 0.01, size=seq_len).astype(np.float32)

        # Exact Einthoven & Goldberger limb leads (MIMIC-IV order: idx 4=aVF, idx 5=aVL)
        lead_iii = lead_ii - lead_i
        lead_avr = -0.5 * (lead_i + lead_ii)
        lead_avf = lead_ii - 0.5 * lead_i
        lead_avl = lead_i - 0.5 * lead_ii

        # Precordial leads V1-V6
        v_scales = [-0.45, -0.25, 0.35, 0.85, 0.95, 0.70]
        precordial = [
            gaussian_train(beat_times - 0.16, 0.025, 0.06)
            + gaussian_train(beat_times, 0.016, s)
            + gaussian_train(beat_times + 0.24, 0.045, 0.20 * (1 if s >= 0 else -0.5))
            + 0.05 * np.sin(2.0 * np.pi * 0.25 * t)
            + rng.normal(0.0, 0.01, size=seq_len).astype(np.float32)
            for s in v_scales
        ]

        leads = [lead_i, lead_ii, lead_iii, lead_avr, lead_avf, lead_avl] + precordial
        ecg[b] = np.stack(leads, axis=0)

    return ecg


def check_einthoven_goldberger(ecg: np.ndarray) -> float:
    """Verify Einthoven/Goldberger residuals on native MIMIC-IV lead ordering."""
    i, ii, iii, avr, avf, avl = [ecg[:, k, :] for k in range(6)]
    res_iii = np.max(np.abs((ii - i) - iii))
    res_avr = np.max(np.abs((-0.5 * (i + ii)) - avr))
    res_avf = np.max(np.abs((ii - 0.5 * i) - avf))
    res_avl = np.max(np.abs((i - 0.5 * ii) - avl))
    return float(max(res_iii, res_avr, res_avf, res_avl))


def main():
    print("=" * 72)
    print("Pre-Hospital Multimodal ECG (v4.3) — Synthetic Smoke Test (No MIMIC Data)")
    print("=" * 72)

    ecg_np = generate_synthetic_12lead_ecg(batch_size=2, seq_len=5000, fs=500.0, seed=42)
    # Check noise-free algebraic relation consistency (bounded by synthetic Gaussian noise)
    max_res = check_einthoven_goldberger(ecg_np)
    print(f"[1/4] Generated synthetic 12-lead ECG: shape={ecg_np.shape}, max Einthoven/Goldberger residual={max_res:.4f} mV")

    try:
        import torch
    except ImportError:
        print("[INFO] PyTorch is not installed in this Python environment.")
        print("       Install dependencies via `pip install -r requirements.txt` to run the full neural forward pass.")
        return

    from train_atten_film_1DAE_v4_3 import (
        TASK_NAMES,
        DebiasedPrehospitalCrossAttnNetV41,
        apply_clinical_monotonicity,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # Instantiate v4.3 matching the 13-feature pre-hospital boundary:
    #   age (1 demo_cont) + trauma flag (1 clin_cat) + 7 vitals/glucose + 4 derived indices (11 clin_cont)
    model = DebiasedPrehospitalCrossAttnNetV41(
        num_demo_cat=2,
        num_demo_cont=1,
        num_clin_cat=1,
        num_clin_cont=11,
        num_clin_cont_raw=11,
        in_channels=12,
        hidden_channels=64,
        d_model=128,
        n_heads=4,
        transformer_layers=2,
        num_tasks=15,
        cat_num_embeddings=16,
        cat_emb_dim=16,
        dropout=0.25,
    ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[2/4] Instantiated DebiasedPrehospitalCrossAttnNetV41 on {device} ({n_params:,} total params)")

    ecg_t = torch.from_numpy(ecg_np).to(device)
    x_demo_cont = torch.tensor([[0.25], [-0.40]], dtype=torch.float32, device=device)  # Standardized Age
    x_clin_cat = torch.tensor([[1], [2]], dtype=torch.long, device=device)             # Non-trauma (1) / Trauma (2)
    x_clin_cont = torch.zeros((2, 11), dtype=torch.float32, device=device)             # Standardized vitals + derived

    with torch.no_grad():
        logits, _, _ = model(ecg_t, x_demo_cont, x_clin_cat, x_clin_cont)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_mono = apply_clinical_monotonicity(probs)

    assert probs_mono.shape == (2, 15), f"Unexpected output shape: {probs_mono.shape}"
    # Verify hard monotonicity: P(ICU stay) >= P(ICU 24h) and P(1d) <= ... <= P(365d)
    assert np.all(probs_mono[:, 7] >= probs_mono[:, 6] - 1e-6), "ICU monotonicity violated!"
    for k in range(8, 13):
        assert np.all(probs_mono[:, k + 1] >= probs_mono[:, k] - 1e-6), f"Mortality monotonicity violated at task {k}!"

    print(f"[3/4] Forward pass & hard clinical monotonicity verified: output shape={probs_mono.shape}")
    print("[4/4] Sample untrained smoke-test probabilities (Case 0):")
    for idx, name in enumerate(TASK_NAMES[:8]):
        print(f"      T{idx + 1:02d} {name:<38s}: {probs_mono[0, idx]:.4f}")
    print("\nSmoke test PASSED! (Probabilities above are from randomly initialized weights.)")


if __name__ == "__main__":
    main()
