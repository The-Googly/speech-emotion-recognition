"""CNN encoder with temporal attention pooling.

The convolutional stack treats the (features x time) array as an image, then
frequency is averaged away and a learned attention head pools over time. The
attention weighting matters for emotion: the cue is usually concentrated in a
few frames rather than spread evenly across the clip, and mean pooling dilutes
it with silence and filler.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Scores each time step, softmaxes over time, returns the weighted sum."""

    def __init__(self, channels: int, hidden: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        # x: (batch, channels, time)
        weights = F.softmax(self.attn(x), dim=2)  # (batch, 1, time)
        pooled = torch.sum(x * weights, dim=2)  # (batch, channels)
        if return_weights:
            return pooled, weights.squeeze(1)
        return pooled


class AudioCNNWithAttention(nn.Module):
    """Two conv blocks, frequency average-pooling, attention over time, MLP head."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.attention_pooling = AttentionPooling(channels=32)

        self.classifier = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (batch, 1, n_features, time)
        x = self.conv(x)  # (batch, 32, n_features//4, time//4)

        t = x.shape[-1]
        x = F.adaptive_avg_pool2d(x, (1, t)).squeeze(2)  # (batch, 32, time//4)

        if return_attention:
            pooled, weights = self.attention_pooling(x, return_weights=True)
            return self.classifier(pooled), weights

        pooled = self.attention_pooling(x)
        return self.classifier(pooled)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
