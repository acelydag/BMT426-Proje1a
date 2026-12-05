from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


def fit_rf(x_train, y_train, x_val, y_val, n_trees: int, seed: int):
    t0 = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=n_trees,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(x_train, y_train)
    elapsed = time.perf_counter() - t0
    val_f1 = float(f1_score(y_val, clf.predict(x_val), average="macro", zero_division=0))
    return clf, {"train_seconds": elapsed, "val_macro_f1": val_f1}


def fit_xgb(x_train, y_train, x_val, y_val, n_classes: int, rounds: int, max_depth: int, lr: float, seed: int):
    t0 = time.perf_counter()
    sw = compute_sample_weight("balanced", y_train)
    clf = XGBClassifier(
        n_estimators=rounds,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        num_class=n_classes if n_classes > 2 else None,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=20,
    )
    clf.fit(
        x_train,
        y_train,
        sample_weight=sw,
        eval_set=[(x_val, y_val)],
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    val_f1 = float(f1_score(y_val, clf.predict(x_val), average="macro", zero_division=0))
    return clf, {"train_seconds": elapsed, "val_macro_f1": val_f1, "best_iteration": int(getattr(clf, "best_iteration", rounds))}
