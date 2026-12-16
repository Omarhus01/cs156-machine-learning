"""The world model's feature groups cover every continuous feature exactly once."""
import sys
from pathlib import Path

import numpy as np
import torch

P3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "src"))
import models  # noqa: E402

FEATURES = (P3 / "data" / "processed" / "feature_columns.txt").read_text().split("\n")


def test_groups_cover_continuous_features_once():
    g = models.Groups(FEATURES)
    assert (len(g.gain), len(g.count), len(g.pos), len(g.fall)) == (40, 68, 20, 12)
    together = np.concatenate([g.gain, g.count, g.pos])
    continuous = [i for i, f in enumerate(FEATURES) if not f.endswith("_down")]
    assert len(set(together)) == len(together)
    assert sorted(together) == continuous


def test_targets_never_negative():
    g = models.Groups(FEATURES)
    R = np.cumsum(np.abs(np.random.default_rng(0).normal(size=(3, 16, len(FEATURES)))), axis=1)
    R[..., [FEATURES.index(c) for c in FEATURES if c.endswith("_down")]] = 0
    y = models.world_targets(R, R, g)
    assert (y["gain"] >= 0).all() and (y["count"] >= 0).all()
    assert y["gain"].shape == (3, 15, 40)

def test_causal_mask_hides_the_future():
    torch.manual_seed(0)
    model = models.WorldTransformer(len(FEATURES), models.Groups(FEATURES)).eval()
    x = torch.randn(2, 15, len(FEATURES))
    changed = x.clone()
    changed[:, 10] += 5.0  # change minute 10 only
    with torch.no_grad():
        before, after = model(x), model(changed)
    for k in before:
        assert torch.allclose(before[k][:, :10], after[k][:, :10], atol=1e-6)  # minutes 0..9 cannot see it
        assert not torch.allclose(before[k][:, 10:], after[k][:, 10:])         # minute 10 on does