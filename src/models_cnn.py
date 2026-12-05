from __future__ import annotations

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Rapor Tablo 3: 2 conv bloğu, GAP, 32-boyut gömme."""

    def __init__(self, in_ch: int, n_classes: int | None = None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(32, n_classes) if n_classes else None

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = self.gap(h).flatten(1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        if self.classifier is None:
            return h
        return self.classifier(h)
