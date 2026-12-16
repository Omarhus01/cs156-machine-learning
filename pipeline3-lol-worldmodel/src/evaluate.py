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


def bootstrap(y, preds, names, n=1000, seed=156):
    """Mean AUC, Brier, log loss and count error of every model on n resamples of the games.
    The same resamples are used for every model, so gaps between models are paired."""
    rng = np.random.default_rng(seed)
    out = {m: [] for m in preds}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        for m, p in preds.items():
            table, count_error = scores(y[idx], p[idx], names)
            out[m].append([*table.loc["mean", ["AUC", "Brier", "log loss"]], count_error])
    cols = ["AUC", "Brier", "log loss", "count error"]
    return {m: pd.DataFrame(v, columns=cols) for m, v in out.items()}


def compare(boot, a, b):
    """Gap a - b on each score, its 95% range, and the share of resamples where a is better."""
    d = boot[a] - boot[b]
    better = pd.concat([d[["AUC"]] > 0, d[["Brier", "log loss", "count error"]] < 0], axis=1).mean()
    return pd.DataFrame({"gap": d.mean(), "low": d.quantile(0.025), "high": d.quantile(0.975),
                         "share a better": better})