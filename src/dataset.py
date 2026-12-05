from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowImageDataset(Dataset):
    def __init__(self, rgb, gaf, rp, y, stats=None):
        self.rgb = torch.from_numpy(np.transpose(rgb, (0, 3, 1, 2)))  # NCHW
        self.gaf = torch.from_numpy(gaf[:, None, :, :])
        self.rp = torch.from_numpy(rp[:, None, :, :])
        self.y = torch.from_numpy(y.astype(np.int64))
        self.stats = stats

    def __len__(self):
        return int(self.y.shape[0])

    def __getitem__(self, i):
        return self.rgb[i], self.gaf[i], self.rp[i], self.y[i]
