from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def _macro_f1(model, loader, device, fusion: bool) -> float:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        if fusion:
            rgb, gaf, rp, y = batch
            logits, _ = model(rgb.to(device), gaf.to(device), rp.to(device))
        else:
            x, y = batch
            logits = model(x.to(device))
        pred = logits.argmax(1).cpu().numpy()
        ys.append(y.numpy())
        ps.append(pred)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def train_torch(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_train: np.ndarray,
    n_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    device: torch.device,
    fusion: bool = False,
) -> dict:
    model.to(device)
    w = class_weights(y_train, n_classes).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_f1 = -1.0
    bad = 0
    t0 = time.perf_counter()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            if fusion:
                rgb, gaf, rp, y = batch
                logits, _ = model(rgb.to(device), gaf.to(device), rp.to(device))
            else:
                x, y = batch
                logits = model(x.to(device))
            loss = crit(logits, y.to(device))
            loss.backward()
            opt.step()
            total += float(loss.item()) * y.size(0)
            n += y.size(0)
        val_f1 = _macro_f1(model, val_loader, device, fusion)
        history.append({"epoch": epoch, "loss": total / max(n, 1), "val_macro_f1": val_f1})
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0
    return {"best_val_macro_f1": best_f1, "epochs_run": history[-1]["epoch"] if history else 0, "train_seconds": elapsed, "history": history}
