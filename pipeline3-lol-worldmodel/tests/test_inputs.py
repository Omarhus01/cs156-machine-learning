"""Tests for the model inputs: nothing after minute 5 leaks in, and rows follow the games' order."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402

FEATS = ["a", "b"]


def fake_minutes(n_games=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"match_id": f"G{g}", "minute": m, "a": rng.normal(), "b": rng.normal()}
            for g in range(n_games) for m in range(16)]
    return pd.DataFrame(rows).sample(frac=1, random_state=seed)  # shuffled rows


def test_no_minute_after_5_leaks_in():
    minutes = fake_minutes()
    games = pd.DataFrame({"match_id": ["G0", "G1", "G2"]})
    X1 = data.direct_inputs(minutes, games, FEATS)
    changed = minutes.copy()
    changed.loc[changed["minute"] > 5, FEATS] *= 1000
    X2 = data.direct_inputs(changed, games, FEATS)
    assert X1.shape == (3, 6, 2)
    assert np.array_equal(X1, X2)


def test_rows_follow_games_order():
    minutes = fake_minutes()
    games = pd.DataFrame({"match_id": ["G0", "G1", "G2"]})
    X = data.direct_inputs(minutes, games, FEATS)
    X_rev = data.direct_inputs(minutes, games.iloc[::-1], FEATS)
    assert np.array_equal(X_rev, X[::-1])


def test_scaler_handles_constant_feature():
    X = np.zeros((4, 6, 2), dtype="float32")
    X[..., 0] = np.arange(4)[:, None]
    mean, std = data.fit_scaler(X)
    assert std[1] == 1.0
    assert np.isfinite((X - mean) / std).all()