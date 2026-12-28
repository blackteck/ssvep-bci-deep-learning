"""Filter-Bank Compact DNN (FB-DNN) inspired by Guney, Oblokulov, & Ozkan (2022).

Architecture (every layer directly maps to SSVEP neurophysiology):
  Input:  (batch, num_subbands=3, num_channels=9, num_samples=250)
  1. Sub-band weighting (1x1 conv across sub-bands -> learns harmonic importance)
  2. Spatial channel mixing (C x 1 conv across 9 occipital electrodes)
  3. Strided temporal downsampling + BatchNorm + ReLU + Dropout
  4. FIR-like frequency-selective temporal convolution + BatchNorm + ReLU + Dropout
  5. Flatten + Dropout + Linear classifier (40 targets: 8.0 - 15.8 Hz)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FBDNN(nn.Module):
    """Compact, explainable Filter-Bank Deep Neural Network for SSVEP classification."""

    def __init__(
        self,
        num_subbands: int = 3,
        num_channels: int = 9,
        num_samples: int = 250,
        num_classes: int = 40,
        spatial_filters: int = 120,
        temporal_filters: int = 120,
        temporal_kernel: int = 10,
        dropout_1: float = 0.1,
        dropout_2: float = 0.1,
        dropout_fc: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_subbands = num_subbands
        self.num_channels = num_channels
        self.num_samples = num_samples
        self.num_classes = num_classes

        # 1. Sub-band combination: learns harmonic weights across [6-50, 14-50, 22-50] Hz
        self.subband_comb = nn.Conv2d(
            in_channels=num_subbands, out_channels=1, kernel_size=1, bias=False
        )
        # Initialize close to decaying harmonic weights (Band 1 > Band 2 > Band 3)
        with torch.no_grad():
            init_w = torch.tensor([1.0 / (i + 1) for i in range(num_subbands)], dtype=torch.float32)
            init_w = init_w / init_w.sum()
            self.subband_comb.weight.copy_(init_w.view(1, num_subbands, 1, 1))

        # 2. Spatial channel mixing across the 9 occipital electrodes
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=spatial_filters,
                kernel_size=(num_channels, 1),
                bias=False,
            ),
            nn.BatchNorm2d(spatial_filters),
        )

        # 3. Strided temporal downsampling (250 -> 125 samples)
        self.temporal_downsample = nn.Sequential(
            nn.Conv2d(
                in_channels=spatial_filters,
                out_channels=spatial_filters,
                kernel_size=(1, 2),
                stride=(1, 2),
                bias=False,
            ),
            nn.BatchNorm2d(spatial_filters),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_1),
        )

        # 4. FIR-like frequency-selective temporal convolution
        pad = temporal_kernel // 2
        self.fir_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=spatial_filters,
                out_channels=temporal_filters,
                kernel_size=(1, temporal_kernel),
                padding=(0, pad),
                bias=False,
            ),
            nn.BatchNorm2d(temporal_filters),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_2),
        )

        # Infer flattened feature size dynamically for any window length
        with torch.no_grad():
            dummy = torch.zeros(1, num_subbands, num_channels, num_samples)
            feat = self._extract_features(dummy)
            flat_dim = int(feat.numel())

        # 5. Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_fc),
            nn.Linear(flat_dim, num_classes),
        )

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.subband_comb(x)          # (B, 1, C, T)
        x = self.spatial_conv(x)          # (B, S_f, 1, T)
        x = self.temporal_downsample(x)   # (B, S_f, 1, T//2)
        x = self.fir_conv(x)              # (B, T_f, 1, T')
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._extract_features(x)
        return self.classifier(feat)

    def get_subband_weights(self) -> torch.Tensor:
        """Return normalized absolute learned weights for each harmonic sub-band."""
        w = self.subband_comb.weight.detach().abs().view(-1)
        return w / (w.sum() + 1e-8)

    def get_spatial_channel_importance(self) -> torch.Tensor:
        """Return normalized L2 norm of learned spatial filter weights per electrode."""
        # spatial_conv[0].weight has shape (spatial_filters, 1, num_channels, 1)
        w = self.spatial_conv[0].weight.detach().squeeze(1).squeeze(-1)  # (F, C)
        imp = torch.norm(w, p=2, dim=0)
        return imp / (imp.sum() + 1e-8)

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(cfg: dict) -> FBDNN:
    """Instantiate `FBDNN` from the loaded YAML configuration dict."""
    m = cfg["model"]
    d = cfg["data"]
    num_samples = int(round(d["window_sec"] * d["sampling_rate"]))
    return FBDNN(
        num_subbands=m["num_subbands"],
        num_channels=m["num_channels"],
        num_samples=num_samples,
        num_classes=m["num_classes"],
        spatial_filters=m["spatial_filters"],
        temporal_filters=m["temporal_filters"],
        temporal_kernel=m["temporal_kernel"],
        dropout_1=m["dropout_1"],
        dropout_2=m["dropout_2"],
        dropout_fc=m["dropout_fc"],
    )
