"""The GeoLifeCLEF attention branch adapted to Sentinel-only pretraining."""

import numpy as np
import torch
from torch import nn


def sentinel_channels(reflectance, mean, std):
    """Mirror the v32 RGB–NIR normalization and derived index channels."""
    raw = np.asarray(reflectance, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 4, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 4, 1, 1)
    if (raw.ndim != 4 or raw.shape[1:] != (4, 64, 64) or not np.isfinite(raw).all()
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Expected finite RGB–NIR patches and valid training statistics")
    values = np.clip((raw - mean) / std, -8, 8)
    red, green, _, nir = raw.transpose(1, 0, 2, 3)
    ndvi = (nir - red) / np.maximum(nir + red, 1e-4)
    ndwi = (green - nir) / np.maximum(green + nir, 1e-4)
    return np.concatenate([values, ndvi[:, None], ndwi[:, None]], axis=1)


class SentinelTransfer(nn.Module):
    """Reuse source image/attention modules with a site-level species head."""

    def __init__(self, base):
        super().__init__()
        self.image = base.image
        self.cls = base.cls
        self.position = nn.Parameter(base.position.detach()[:, :65].clone())
        self.encoder = base.encoder
        self.norm = base.norm
        self.head = base.head

    def features(self, x):
        patches = self.image(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), patches], dim=1)
        encoded = self.encoder(tokens + self.position)
        return self.norm(torch.cat([encoded[:, 0], encoded[:, 1:].mean(1)], dim=1))

    def forward(self, x):
        return self.head(self.features(x))
