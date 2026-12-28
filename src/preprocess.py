"""Signal preprocessing and feature helpers for Wang et al. (2017) SSVEP data.

Steps implemented:
1. Occipital channel selection (9 channels: Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2)
2. Visual latency compensation (+0.14 s after cue onset at 0.50 s)
3. Time-window slicing (default 1.0 s -> 250 samples at 250 Hz)
4. 3-band zero-phase Chebyshev Type-I bandpass filter bank (sosfiltfilt)
5. Per-trial, per-channel, per-band z-score normalization
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from scipy import signal


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"

# Standard Wang et al. (2017) 40-target frequencies if Freq_Phase.mat is absent.
# Matches 8.0 to 15.8 Hz in 0.2 Hz steps (row-major 5x8 matrix ordering).
def default_target_freqs(
    freq_start: float = 8.0, freq_step: float = 0.2, num_classes: int = 40
) -> np.ndarray:
    """Return the 40 stimulus frequencies (8.0..15.8 Hz, step 0.2 Hz)."""
    return np.round(freq_start + np.arange(num_classes) * freq_step, 2)


def load_config(path: str | Path | None = None) -> dict:
    """Load YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_filter_bank(
    subbands: Sequence[Sequence[float]],
    fs: float = 250.0,
    order: int = 4,
    ripple_db: float = 0.5,
) -> list[np.ndarray]:
    """Create Chebyshev Type-I bandpass filters in second-order sections (SOS) form.

    Using SOS + zero-phase `sosfiltfilt` avoids numerical instability and
    preserves JFPM phase information.
    """
    nyq = 0.5 * fs
    filters: list[np.ndarray] = []
    for low_hz, high_hz in subbands:
        low = max(low_hz / nyq, 1e-4)
        high = min(high_hz / nyq, 0.999)
        sos = signal.cheby1(
            N=order, rp=ripple_db, Wn=[low, high], btype="bandpass", output="sos"
        )
        filters.append(sos)
    return filters


def preprocess_trial(
    trial_eeg: np.ndarray,
    fs: float = 250.0,
    cue_offset_sec: float = 0.50,
    visual_latency_sec: float = 0.14,
    window_sec: float = 1.00,
    channel_indices: Sequence[int] | None = None,
    sos_filters: list[np.ndarray] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Preprocess a single EEG trial into shape `(num_subbands, num_channels, num_samples)`.

    Args:
        trial_eeg: Array of shape `(C_raw, T_raw)`. If `C_raw == 64` and
            `channel_indices` is provided, occipital channels are selected.
            If `T_raw` is already `num_samples`, cropping is skipped.
    """
    x = np.asarray(trial_eeg, dtype=np.float32)
    if channel_indices is not None and x.shape[0] > len(channel_indices):
        x = x[list(channel_indices), :]

    num_samples = int(round(window_sec * fs))
    start = int(round((cue_offset_sec + visual_latency_sec) * fs))
    if x.shape[1] >= start + num_samples:
        x = x[:, start : start + num_samples]
    elif x.shape[1] > num_samples:
        x = x[:, :num_samples]
    elif x.shape[1] < num_samples:
        pad = num_samples - x.shape[1]
        x = np.pad(x, ((0, 0), (0, pad)), mode="constant")

    if sos_filters is None:
        sos_filters = build_filter_bank(
            [[6.0, 50.0], [14.0, 50.0], [22.0, 50.0]], fs=fs
        )

    bands = []
    for sos in sos_filters:
        filtered = signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)
        if normalize:
            mean = filtered.mean(axis=-1, keepdims=True)
            std = filtered.std(axis=-1, keepdims=True) + 1e-6
            filtered = (filtered - mean) / std
        bands.append(filtered)

    return np.stack(bands, axis=0)  # (S, C, T)


def compute_psd(
    x_channel_time: np.ndarray,
    fs: float = 250.0,
    fmax: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute averaged Power Spectral Density (FFT magnitude^2) across channels.

    Args:
        x_channel_time: Array of shape `(C, T)` or `(T,)`.
    Returns:
        freqs (Hz), mean_power
    """
    arr = np.asarray(x_channel_time, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[-1]
    window = np.hanning(n)
    fft_vals = np.fft.rfft(arr * window[None, :], axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = (np.abs(fft_vals) ** 2).mean(axis=0) / (np.sum(window**2) + 1e-12)
    mask = freqs <= fmax
    return freqs[mask], power[mask]


def generate_synthetic_ssvep_trial(
    freq_hz: float,
    phase_rad: float = 0.0,
    fs: float = 250.0,
    window_sec: float = 1.0,
    num_channels: int = 9,
    snr_db: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a realistic synthetic 9-channel SSVEP trial for local smoke testing / UI preview.

    Embeds fundamental f0, 2nd harmonic 2f0, and 3rd harmonic 3f0 strongest in
    occipital channels (O1, Oz, O2) plus pink-like background EEG noise.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = int(round(fs * window_sec))
    t = np.arange(n, dtype=np.float32) / fs

    # Stronger response near O1, Oz, O2 (last 3 channels in 9-ch occipital layout)
    spatial_gains = np.array([0.45, 0.55, 0.65, 0.72, 0.65, 0.55, 0.90, 1.00, 0.90], dtype=np.float32)
    if num_channels != 9:
        spatial_gains = np.linspace(0.5, 1.0, num_channels, dtype=np.float32)

    clean = (
        1.00 * np.sin(2 * np.pi * freq_hz * t + phase_rad)
        + 0.45 * np.sin(2 * np.pi * 2 * freq_hz * t + 2 * phase_rad)
        + 0.20 * np.sin(2 * np.pi * 3 * freq_hz * t + 3 * phase_rad)
    ).astype(np.float32)

    sig = spatial_gains[:, None] * clean[None, :]
    noise = rng.standard_normal((num_channels, n)).astype(np.float32)
    # Mild 1/f smoothing for EEG-like noise
    b, a = signal.butter(2, 0.25, btype="lowpass")
    noise = signal.filtfilt(b, a, noise, axis=-1).astype(np.float32)

    sig_power = float(np.mean(sig**2)) + 1e-8
    noise_power = float(np.mean(noise**2)) + 1e-8
    desired_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = noise * np.sqrt(desired_noise_power / noise_power)
    return (sig + noise).astype(np.float32)
