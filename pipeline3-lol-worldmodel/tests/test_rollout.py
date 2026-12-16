"""The rollout keeps the game rules even when the world model tries to break them."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import rollout  # noqa: E402

FEATURES = ["p1_totalGold", "p1_position.x"] + [f"{t}_down" for t in data.FALLABLE]


class Pushy:
    """Pushes every continuous feature far down and gives every tower a fall chance of 1."""

    def __init__(self, rules):
        self.rules = rules

    def step(self, S, R, t):
        mu = np.full((len(S), len(self.rules.cont)), -1e6)
        return mu, np.zeros_like(mu), np.ones((len(S), len(data.FALLABLE)))


def run(end):
    rules = rollout.Rules(FEATURES)
    R0 = np.zeros((2, 16, len(FEATURES)))
    R0[:, :, 0] = 500  # gold
    zeros, ones = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    return rollout.rollout(Pushy(rules), R0, zeros, ones, rules, end=end, n_futures=3, keep=True)


def test_counts_never_drop_and_positions_stay_on_map():
    _, R = run(end=7)
    assert (R[:, :, 6:, 0] >= 500).all()
    assert (R[:, :, 6:, 1] >= 0).all()


def test_lane_order_and_fallen_towers_stay_down():
    shares, R = run(end=7)
    outer = [FEATURES.index(f"{t}_down") for t in data.FALLABLE if t.endswith("OUTER")]
    inner = [FEATURES.index(f"{t}_down") for t in data.FALLABLE if t.endswith("INNER")]
    assert (R[:, :, 6, outer] == 1).all() and (R[:, :, 6, inner] == 0).all()  # minute 6: only outers
    assert (R[:, :, 7, inner] == 1).all()                                     # minute 7: inners follow
    assert (np.diff(R[:, :, 5:, outer + inner], axis=2) >= 0).all()           # never back up
    assert (shares == 1).all()