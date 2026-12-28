"""Explainable AI (XAI) utilities for FB-DNN SSVEP classification.

Provides pure-PyTorch Integrated Gradients mapped to:
1. Spectral Relevance (frequency bins in Hz vs. raw PSD — confirms f0, 2f0, 3f0)
2. Occipital Channel Relevance (9 electrodes: Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2)
3. Sub-band Contribution (learned model weights + input attribution share)
4. Temporal Saliency (attribution envelope over the 1.0 s EEG window)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def integrated_gradients(
    model: nn.Module,
    x_np: np.ndarray,
    target_class: int | None = None,
    steps: int = 24,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute Integrated Gradients attribution for a single trial `(S, C, T)`.

    Returns:
        attributions: Array of shape `(S, C, T)`.
        target_class: Predicted (or requested) class index.
        probs: Softmax probability vector of shape `(num_classes,)`.
    """
    model.eval()
    x_tensor = torch.tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    if target_class is None:
        target_class = int(np.argmax(probs))

    baseline = torch.zeros_like(x_tensor)
    scaled_inputs = [
        baseline + (float(k) / steps) * (x_tensor - baseline) for k in range(1, steps + 1)
    ]

    total_grad = torch.zeros_like(x_tensor)
    for inp in scaled_inputs:
        inp = inp.detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out = model(inp)
        score = out[0, target_class]
        score.backward()
        total_grad += inp.grad.detach()

    avg_grad = total_grad / float(steps)
    ig = ((x_tensor - baseline) * avg_grad).squeeze(0).cpu().numpy()
    return ig.astype(np.float32), target_class, probs


def explain_trial(
    model: nn.Module,
    x_np: np.ndarray,
    fs: float = 250.0,
    target_class: int | None = None,
    steps: int = 24,
    fmax: float = 50.0,
    device: str | torch.device = "cpu",
) -> dict:
    """Compute full spectral, spatial, sub-band, and temporal XAI explanation."""
    ig, cls_idx, probs = integrated_gradients(
        model=model, x_np=x_np, target_class=target_class, steps=steps, device=device
    )

    # 1. Spectral relevance: FFT magnitude of Integrated Gradients across time
    #    Mask out <5 Hz DC/drift so normalization highlights real SSVEP bands (6-50 Hz)
    n = ig.shape[-1]
    ig_centered = ig - ig.mean(axis=-1, keepdims=True)
    window = np.hanning(n)
    ig_fft = np.fft.rfft(ig_centered * window[None, None, :], axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= 5.0) & (freqs <= fmax)
    spec_rel = np.abs(ig_fft).mean(axis=(0, 1))[mask]
    spec_rel = spec_rel / (spec_rel.max() + 1e-8)

    # 2. Occipital channel relevance (attribution energy per electrode)
    ch_rel = np.mean(np.abs(ig), axis=(0, 2))
    ch_rel = ch_rel / (ch_rel.sum() + 1e-8)

    # 3. Sub-band contribution (attribution share + learned weights)
    sb_attr = np.mean(np.abs(ig), axis=(1, 2))
    sb_attr = sb_attr / (sb_attr.sum() + 1e-8)
    sb_weights = model.get_subband_weights().cpu().numpy()

    # 4. Temporal saliency envelope
    time_rel = np.mean(np.abs(ig), axis=(0, 1))
    time_rel = time_rel / (time_rel.max() + 1e-8)

    # 5. Learned global spatial filter weights
    global_ch_weights = model.get_spatial_channel_importance().cpu().numpy()

    return {
        "predicted_class": cls_idx,
        "confidence": float(probs[cls_idx]),
        "probs": probs,
        "freqs_hz": freqs[mask],
        "spectral_relevance": spec_rel,
        "channel_relevance": ch_rel,
        "global_channel_weights": global_ch_weights,
        "subband_attribution": sb_attr,
        "subband_weights": sb_weights,
        "time_saliency": time_rel,
    }
