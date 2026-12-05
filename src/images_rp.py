from __future__ import annotations

import numpy as np


def recurrence_plot(x: np.ndarray, eps: float) -> np.ndarray:
    """R_ij = 1{|x_i - x_j| <= eps}. x [0,1] ölçekli. Köşegen 1."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    d = np.abs(x[:, None] - x[None, :])
    r = (d <= float(eps)).astype(np.float32)
    np.fill_diagonal(r, 1.0)
    return r


def recurrence_plot_batch(x: np.ndarray, eps: float) -> np.ndarray:
    """x: (n, L) → (n, L, L) float32."""
    x = np.asarray(x, dtype=np.float64)
    d = np.abs(x[:, :, None] - x[:, None, :])
    r = (d <= float(eps)).astype(np.float32)
    eye = np.eye(x.shape[1], dtype=np.float32)
    r = np.maximum(r, eye)
    return r
