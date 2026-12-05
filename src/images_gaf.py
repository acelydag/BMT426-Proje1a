from __future__ import annotations

import numpy as np


def gramian_angular_field(x: np.ndarray) -> np.ndarray:
    """GASF: G_ij = cos(phi_i + phi_j), x önce [0,1] varsayılır.

    Dönen matris CNN için [0,1] ölçeklenmiş 32x32 float32.
    Ham G [-1,1] içindedir; (G+1)/2 ile kaydırılır.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = np.clip(x, 0.0, 1.0)
    x_hat = np.clip(2.0 * x - 1.0, -1.0, 1.0)
    phi = np.arccos(x_hat)
    g = np.cos(phi[:, None] + phi[None, :])
    g01 = ((g + 1.0) / 2.0).astype(np.float32)
    return g01


def gaf_raw(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = np.clip(x, 0.0, 1.0)
    x_hat = np.clip(2.0 * x - 1.0, -1.0, 1.0)
    phi = np.arccos(x_hat)
    return np.cos(phi[:, None] + phi[None, :]).astype(np.float32)


def gramian_angular_field_batch(x: np.ndarray) -> np.ndarray:
    """x: (n, L) [0,1] → (n, L, L) float32, CNN için (G+1)/2."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    x_hat = np.clip(2.0 * x - 1.0, -1.0, 1.0)
    phi = np.arccos(x_hat)
    g = np.cos(phi[:, :, None] + phi[:, None, :])
    return ((g + 1.0) / 2.0).astype(np.float32)
