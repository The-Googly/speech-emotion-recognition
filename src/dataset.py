"""Torch dataset wrapper around the extracted feature arrays."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    """Wraps (N, n_features, time) features and (N,) integer labels.

    Emits tensors shaped (1, n_features, time) so the arrays can be fed to a
    2-D CNN as single-channel images.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        if len(features) != len(labels):
            raise ValueError(
                f"features and labels differ in length: {len(features)} vs {len(labels)}"
            )
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx].unsqueeze(0), self.labels[idx]


def standardise(train_features: np.ndarray, *others: np.ndarray):
    """Per-channel standardisation fitted on the training split only.

    Statistics are computed over (samples, time) for each of the feature
    channels, so log-mel energies and MFCC deltas end up on comparable scales.
    Fitting on train alone keeps validation and test data out of the statistics.
    """
    mean = train_features.mean(axis=(0, 2), keepdims=True)
    std = train_features.std(axis=(0, 2), keepdims=True) + 1e-8

    scaled = [(train_features - mean) / std]
    scaled.extend((arr - mean) / std for arr in others)
    return (*scaled, (mean, std))
