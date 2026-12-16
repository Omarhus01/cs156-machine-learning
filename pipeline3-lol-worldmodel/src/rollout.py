"""Play games forward from minute 5 to minute 15 with a world model."""
import numpy as np

import data

CUMULATIVE_ENDS = ("totalGold", "xp", "level", "minionsKilled", "jungleMinionsKilled",
                   "kills", "deaths", "assists", "DRAGON", "HORDE", "plates")


def _idx(items):
    return np.array(items, dtype=int)


class Rules:
    """Feature index sets for the game rules applied at every step."""

    def __init__(self, features):
        self.cont = _idx([i for i, f in enumerate(features) if not f.endswith("_down")])
        self.cumulative = _idx([i for i, f in enumerate(features)
                                if not f.endswith("_down") and f.endswith(CUMULATIVE_ENDS)])
        self.plates = _idx([i for i, f in enumerate(features) if f.endswith("_plates")])
        self.level = _idx([i for i, f in enumerate(features) if f.endswith("_level")])
        self.position = _idx([i for i, f in enumerate(features) if "position" in f])
        self.fallable = _idx([features.index(f"{t}_down") for t in data.FALLABLE])
        self.prereq = _idx([features.index(f"{data.prerequisite(t)}_down") if data.prerequisite(t) else -1
                            for t in data.FALLABLE])
        self.outer = _idx([features.index(f"{t}_down") for t in data.OUTER])
        self.outer_in_fall = _idx([i for i, t in enumerate(data.FALLABLE) if t.endswith("_OUTER")])


def rollout(world, R0, mean, std, rules, start=5, end=15, n_futures=100, seed=156, chunk=50,
            keep=False, ctx=None, hazard=False):
    """R0: raw states of real games (games, minutes, features); only minutes 0..start are used.
    Returns the share of futures with each outer tower down at `end` (games, 6); with keep=True also
    every future's raw states; with hazard=True also the mean over futures of each outer tower's summed
    hazard (h counted only in minutes where the tower could fall)."""
    rng = np.random.default_rng(seed)
    shares, kept, hz = [], [], []
    for g0 in range(0, len(R0), chunk):
        R = np.repeat(R0[g0:g0 + chunk, :start + 1], n_futures, axis=0).astype("float64")
        c = None if ctx is None else np.repeat(ctx[g0:g0 + chunk], n_futures)
        cum = np.zeros((len(R), len(rules.outer_in_fall)))
        for t in range(start, end):
            now = R[:, t]
            nxt = now.copy()
            if hasattr(world, "sample"):
                nxt[:, rules.cont], haz = world.sample((R - mean) / std, R, t, rng, c)
            else:
                mu, sigma, haz = world.step((R - mean) / std, R, t)
                sample = mu + sigma * rng.standard_normal(mu.shape)
                nxt[:, rules.cont] = sample * std[rules.cont] + mean[rules.cont]
            nxt[:, rules.cumulative] = np.maximum(nxt[:, rules.cumulative], now[:, rules.cumulative])
            nxt[:, rules.plates] = np.clip(nxt[:, rules.plates], 0, 5)
            nxt[:, rules.level] = np.clip(nxt[:, rules.level], 1, 18)
            nxt[:, rules.position] = np.clip(nxt[:, rules.position], 0, 15000)
            pre_down = np.where(rules.prereq >= 0, now[:, rules.prereq], 1)
            can_fall = (now[:, rules.fallable] == 0) & (pre_down == 1)
            cum += haz[:, rules.outer_in_fall] * can_fall[:, rules.outer_in_fall]
            falls = (rng.random(haz.shape) < haz) & can_fall
            nxt[:, rules.fallable] = np.maximum(now[:, rules.fallable], falls)
            R = np.concatenate([R, nxt[:, None]], axis=1)
        final = R[:, end].reshape(-1, n_futures, R.shape[-1])
        shares.append(final[:, :, rules.outer].mean(axis=1))
        hz.append(cum.reshape(-1, n_futures, cum.shape[-1]).mean(axis=1))
        if keep:
            kept.append(R.reshape(-1, n_futures, *R.shape[1:]).astype("float32"))
    out = [np.concatenate(shares)]
    if keep:
        out.append(np.concatenate(kept))
    if hazard:
        out.append(np.concatenate(hz))
    return out[0] if len(out) == 1 else tuple(out)