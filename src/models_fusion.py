from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_cnn import SmallCNN


class FusionNet(nn.Module):
    def __init__(self, n_classes: int, mode: str = "adaptive"):
        super().__init__()
        if mode not in {"concat", "equal", "adaptive"}:
            raise ValueError(mode)
        self.mode = mode
        self.rgb = SmallCNN(3, n_classes=None)
        self.gaf = SmallCNN(1, n_classes=None)
        self.rp = SmallCNN(1, n_classes=None)
        if mode == "concat":
            self.head = nn.Linear(96, n_classes)
            self.gate = None
        else:
            self.head = nn.Linear(32, n_classes)
            self.gate = (
                nn.Sequential(nn.Linear(96, 16), nn.ReLU(), nn.Linear(16, 3))
                if mode == "adaptive"
                else None
            )

    def embeddings(self, rgb, gaf, rp):
        return self.rgb.embed(rgb), self.gaf.embed(gaf), self.rp.embed(rp)

    def fuse(self, er, eg, ep, drop=None):
        """drop: küme {'rgb','gaf','rp'} — ablation için vektörü sıfırla."""
        if drop:
            if "rgb" in drop:
                er = torch.zeros_like(er)
            if "gaf" in drop:
                eg = torch.zeros_like(eg)
            if "rp" in drop:
                ep = torch.zeros_like(ep)
        if self.mode == "concat":
            return torch.cat([er, eg, ep], dim=1), None
        if self.mode == "equal":
            n = 3 - (len(drop) if drop else 0)
            n = max(n, 1)
            return (er + eg + ep) / n, None
        cat = torch.cat([er, eg, ep], dim=1)
        w = F.softmax(self.gate(cat), dim=1)
        fused = w[:, 0:1] * er + w[:, 1:2] * eg + w[:, 2:3] * ep
        return fused, w

    def forward(self, rgb, gaf, rp, drop=None):
        er, eg, ep = self.embeddings(rgb, gaf, rp)
        fused, w = self.fuse(er, eg, ep, drop=drop)
        return self.head(fused), w
