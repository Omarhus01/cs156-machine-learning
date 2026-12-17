"""Team swap: mirroring twice gives the game back, sides really swap, towers land near their counterparts."""
import sys
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "src"))
import augment  # noqa: E402
import data  # noqa: E402

FEATURES = (P3 / "data" / "processed" / "feature_columns.txt").read_text().split("\n")


def test_mirror_twice_gives_the_game_back():
    R = np.random.default_rng(0).normal(size=(2, 16, len(FEATURES))) * 1000
    assert np.allclose(augment.mirror(augment.mirror(R, FEATURES), FEATURES), R)


def test_sides_swap():
    R = np.zeros((1, 1, len(FEATURES)))
    R[..., FEATURES.index("p1_totalGold")] = 500
    R[..., FEATURES.index("t100_BOT_OUTER_down")] = 1
    M = augment.mirror(R, FEATURES)
    assert M[..., FEATURES.index("p6_totalGold")] == 500 and M[..., FEATURES.index("p1_totalGold")] == 0
    assert M[..., FEATURES.index("t200_BOT_OUTER_down")] == 1 and M[..., FEATURES.index("t100_BOT_OUTER_down")] == 0


def test_towers_land_near_their_counterparts():
    where = {name: pos for pos, name in data.TOWERS.items()}
    for name, (x, y) in where.items():
        if name.startswith("t100_"):
            rx, ry = augment.reflect(x, y)
            cx, cy = where["t200_" + name[5:]]
            assert np.hypot(rx - cx, ry - cy) < 750, name


def test_targets_swap():
    y = np.array([[1, 0, 0, 0, 0, 1]])
    assert (augment.mirror_targets(y) == np.array([[0, 0, 1, 1, 0, 0]])).all()