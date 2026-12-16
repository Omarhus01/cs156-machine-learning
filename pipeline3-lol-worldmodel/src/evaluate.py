"""Scores for the 6 outer-tower predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def scores(y, p, names):
    """Per tower: AUC, Brier, log loss. Plus the error in the number of outer towers down per game."""
    p = np.clip(p, EPS, 1 - EPS)
    rows = {}
    for j, name in enumerate(names):
        yj, pj = y[:, j], p[:, j]
        rows[name] = {
            "AUC": roc_auc_score(yj, pj),
            "Brier": np.mean((pj - yj) ** 2),
            "log loss": -np.mean(yj * np.log(pj) + (1 - yj) * np.log(1 - pj)),
        }
    table = pd.DataFrame(rows).T
    table.loc["mean"] = table.mean()
    count_error = np.mean(np.abs(p.sum(axis=1) - y.sum(axis=1)))
    return table, count_error