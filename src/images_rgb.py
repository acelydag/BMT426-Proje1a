from __future__ import annotations

import numpy as np
import pandas as pd

from .columns import BLUE_FEATURES, GREEN_FEATURES, RED_FEATURES


def _pad_row(mat: np.ndarray, width: int = 32) -> np.ndarray:
    n, k = mat.shape
    out = np.zeros((n, width), dtype=np.float32)
    out[:, : min(k, width)] = mat[:, : min(k, width)]
    return out


def rgb_from_window(
    flows: pd.DataFrame,
    mins: dict[str, float],
    maxs: dict[str, float],
    image_size: int = 32,
) -> np.ndarray:
    """32x32x3, değerler [0, 1]. Ölçek eğitim min-max."""

    def channel(feats: list[str]) -> np.ndarray:
        cols = []
        for f in feats:
            x = flows[f].to_numpy(dtype=np.float64)
            lo, hi = mins[f], maxs[f]
            if hi <= lo:
                z = np.zeros_like(x, dtype=np.float32)
            else:
                z = np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            cols.append(z)
        mat = np.stack(cols, axis=1)
        return _pad_row(mat, image_size)

    r = channel(RED_FEATURES)
    g = channel(GREEN_FEATURES)
    b = channel(BLUE_FEATURES)
    img = np.stack([r, g, b], axis=-1)  # H, W, C
    return img.astype(np.float32)


def rgb_from_blocks(
    block: np.ndarray,
    feature_names: list[str],
    mins: dict[str, float],
    maxs: dict[str, float],
    image_size: int = 32,
) -> np.ndarray:
    """block: (n, 32, F) ALL_IMAGE_FEATURES sırası → (n, 32, 32, 3)."""
    name_to_j = {f: j for j, f in enumerate(feature_names)}
    n, length, _ = block.shape
    out = np.zeros((n, length, image_size, 3), dtype=np.float32)
    for ch, feats in enumerate((RED_FEATURES, GREEN_FEATURES, BLUE_FEATURES)):
        for c, f in enumerate(feats):
            if c >= image_size:
                break
            j = name_to_j[f]
            x = block[:, :, j]
            lo, hi = mins[f], maxs[f]
            if hi > lo:
                out[:, :, c, ch] = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out
