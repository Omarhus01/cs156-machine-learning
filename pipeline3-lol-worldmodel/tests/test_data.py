"""Tests for src/data.py: tower matching, one hand-checked game, running counts, the split, the target."""
import sys
from pathlib import Path

import pandas as pd
import pytest

P3 = Path(__file__).resolve().parents[1]
ROOT = P3.parent
sys.path.insert(0, str(P3 / "src"))
import data  # noqa: E402

RAW_GAME = ROOT / "pipeline2-lol-rank" / "data" / "raw" / "timelines" / "EUN1_3996782060.json.gz"
GAMES = P3 / "data" / "processed" / "games.parquet"
MINUTES = P3 / "data" / "processed" / "minutes_features.parquet"


def event(x, y, team):
    return {"position": {"x": x, "y": y}, "teamId": team}


def test_tower_name_exact_and_nearby():
    assert data.tower_name(event(13866, 4505, 200)) == "t200_BOT_OUTER"
    assert data.tower_name(event(13861, 4516, 200)) == "t200_BOT_OUTER"  # logged a few units off


def test_tower_name_rejects_far_or_wrong_team():
    with pytest.raises(KeyError):
        data.tower_name(event(7000, 7000, 100))   # middle of the map, no tower
    with pytest.raises(KeyError):
        data.tower_name(event(13866, 4505, 100))  # red tower with a blue teamId


@pytest.fixture(scope="module")
def one_game():
    if not RAW_GAME.exists():
        pytest.skip("raw timelines not on this machine")
    return pd.DataFrame(data.parse_game(RAW_GAME)).fillna(0).set_index("minute")


def test_hand_checked_game(one_game):
    # blue bot outer plates broke at 3:52, 5:21, 5:53, 8:45, 10:24; the tower fell at 10:xx
    assert one_game.loc[5, "t100_BOT_OUTER_plates"] == 1
    assert one_game.loc[10, "t100_BOT_OUTER_plates"] == 4
    assert one_game.loc[10, "t100_BOT_OUTER_down"] == 0
    assert one_game.loc[15, "t100_BOT_OUTER_down"] == 1
    # three more outer towers fell at 14:xx; red bot outer only at 17:xx
    for t in ("t100_MID_OUTER", "t200_MID_OUTER", "t200_TOP_OUTER"):
        assert one_game.loc[15, f"{t}_down"] == 1
    assert one_game.loc[15, "t200_BOT_OUTER_down"] == 0


def test_counts_never_go_down(one_game):
    counts = [c for c in one_game.columns
              if c.endswith(("_down", "_plates", "_kills", "_deaths", "_assists", "_DRAGON", "_HORDE"))]
    assert len(one_game) == 16
    assert (one_game[counts].diff().iloc[1:] >= 0).all().all()
    assert one_game.loc[0, [c for c in counts if c.endswith("_down")]].sum() == 0


@pytest.fixture(scope="module")
def games():
    if not GAMES.exists():
        pytest.skip("games.parquet not built yet")
    return pd.read_parquet(GAMES)


def test_split_by_game(games):
    assert games["match_id"].is_unique
    assert set(games["split"]) == {"train", "val", "test", "showcase"}
    assert (games.loc[games["source"] == "replay", "split"] == "showcase").all()
    assert (games.loc[games["source"] == "ladder", "split"] != "showcase").all()
    share = games.loc[games["source"] == "ladder", "split"].value_counts(normalize=True)
    for name, target in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(share[name] - target) < 0.01


def test_target_matches_minute_15(games):
    if not MINUTES.exists():
        pytest.skip("minutes_features.parquet not built yet")
    cols = [f"{t}_down" for t in data.OUTER]
    at15 = pd.read_parquet(MINUTES, columns=["match_id", "minute"] + cols)
    at15 = at15[at15["minute"] == 15].set_index("match_id")[cols]
    target = games.set_index("match_id")[[f"{t}_down15" for t in data.OUTER]]
    target.columns = cols
    assert (at15.loc[target.index].astype(int) == target.astype(int)).all().all()