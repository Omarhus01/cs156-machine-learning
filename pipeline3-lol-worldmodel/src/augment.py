"""Team swap: every game seen from the other side, so the training data doubles."""
import re

import numpy as np

# Positions are reflected across the line x + y = MAP_C, so the duo lane stays the duo lane.
# MAP_C comes from the 22 tower positions; towers land 20 to ~700 units from their counterparts.
MAP_C = 14870


def mirror_index(features):
    """For each feature, the index of its counterpart when blue and red swap sides."""
    idx = {f: i for i, f in enumerate(features)}

    def swap(f):
        m = re.match(r"p(\d+)_(.*)", f)
        if m:
            p = int(m.group(1))
            return f"p{p + 5 if p <= 5 else p - 5}_{m.group(2)}"
        if f.startswith("t100_"):
            return "t200_" + f[5:]
        if f.startswith("t200_"):
            return "t100_" + f[5:]
        return f

    return np.array([idx[swap(f)] for f in features])


def mirror(R, features):
    """Raw states (..., features) with blue and red swapped: players 1-5 <-> 6-10, team and tower
    columns swapped, positions reflected across the map's diagonal."""
    out = R[..., mirror_index(features)].copy()
    xs = [i for i, f in enumerate(features) if f.endswith("position.x")]
    ys = [i for i, f in enumerate(features) if f.endswith("position.y")]
    old_x = out[..., xs].copy()
    out[..., xs] = MAP_C - out[..., ys]
    out[..., ys] = MAP_C - old_x
    return out


def mirror_targets(y):
    """The 6 outer-tower targets (blue top, mid, bot, red top, mid, bot) with sides swapped."""
    return y[..., [3, 4, 5, 0, 1, 2]]


def reflect(x, y):
    """Where a map position lands after the mirror."""
    return MAP_C - y, MAP_C - x