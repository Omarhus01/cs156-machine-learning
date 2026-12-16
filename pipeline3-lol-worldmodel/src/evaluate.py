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


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_temperature(p, T):
    """Divide the log-odds by T: T > 1 pulls chances toward 50%, T < 1 pushes them away. Order is kept."""
    return 1 / (1 + np.exp(-_logit(p) / T))


def fit_temperature(y, p, grid=np.arange(0.5, 2.001, 0.01)):
    """The T in grid with the lowest log loss on (y, p): one number per model, fit on validation games."""
    def log_loss(q):
        q = np.clip(q, EPS, 1 - EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    losses = [log_loss(apply_temperature(p, T)) for T in grid]
    return float(grid[int(np.argmin(losses))])


def reliability(y, p, n_bins=10):
    """Pooled over towers: per bin of predicted chance, the mean prediction, the real share and the count."""
    y, p = y.ravel(), p.ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "y": y})
    return df.groupby("bin").agg(predicted=("p", "mean"), real=("y", "mean"), n=("y", "size"))


def ece(y, p, n_bins=10):
    """Expected calibration error: gap between predicted and real share per bin, weighted by bin size."""
    r = reliability(y, p, n_bins)
    return float((r["n"] / r["n"].sum() * (r["predicted"] - r["real"]).abs()).sum())