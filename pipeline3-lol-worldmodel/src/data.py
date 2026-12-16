"""Parse raw match timelines into one row per game per minute (minutes 0 to 15)."""
import gzip
import json
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split



LAST_MINUTE = 15

# tower position -> name; from BUILDING_KILL events (22 towers, 11 per team)
TOWERS = {
    (10504, 1029): "t100_BOT_OUTER", (6919, 1483): "t100_BOT_INNER", (4281, 1253): "t100_BOT_BASE",
    (5846, 6396): "t100_MID_OUTER", (5048, 4812): "t100_MID_INNER", (3651, 3696): "t100_MID_BASE",
    (981, 10441): "t100_TOP_OUTER", (1512, 6699): "t100_TOP_INNER", (1169, 4287): "t100_TOP_BASE",
    (1748, 2270): "t100_NEXUS_1", (2177, 1807): "t100_NEXUS_2",
    (13866, 4505): "t200_BOT_OUTER", (13327, 8226): "t200_BOT_INNER", (13624, 10572): "t200_BOT_BASE",
    (8955, 8510): "t200_MID_OUTER", (9767, 10113): "t200_MID_INNER", (11134, 11207): "t200_MID_BASE",
    (4318, 13875): "t200_TOP_OUTER", (7943, 13411): "t200_TOP_INNER", (10481, 13650): "t200_TOP_BASE",
    (12611, 13084): "t200_NEXUS_1", (13052, 12612): "t200_NEXUS_2",
}


def tower_name(e):
    """Nearest tower to the event's position; must be within 300 units and on the event's team."""
    x, y = e["position"]["x"], e["position"]["y"]
    (tx, ty), name = min(TOWERS.items(), key=lambda it: (it[0][0] - x) ** 2 + (it[0][1] - y) ** 2)
    if (tx - x) ** 2 + (ty - y) ** 2 > 300 ** 2 or not name.startswith(f"t{e['teamId']}_"):
        raise KeyError(f"no tower near {(x, y)} for team {e['teamId']}")
    return name


def _count(e, c):
    """Add one event to the running counts."""
    kind = e["type"]
    if kind == "CHAMPION_KILL":
        c[f"p{e['victimId']}_deaths"] += 1
        if e.get("killerId", 0) > 0:
            c[f"p{e['killerId']}_kills"] += 1
        for a in e.get("assistingParticipantIds", []):
            c[f"p{a}_assists"] += 1
        c[f"t{200 if e['victimId'] <= 5 else 100}_kills"] += 1
    elif kind == "BUILDING_KILL" and e.get("buildingType") == "TOWER_BUILDING":
        c[f"{tower_name(e)}_down"] = 1
    elif kind == "BUILDING_KILL":
        c[f"t{e['teamId']}_inhibitors_lost"] += 1
    elif kind == "TURRET_PLATE_DESTROYED":
        c[f"{tower_name(e)}_plates"] += 1
    elif kind == "ELITE_MONSTER_KILL":
        c[f"t{e['killerTeamId']}_{e['monsterType']}"] += 1
    elif kind == "WARD_PLACED" and e.get("creatorId", 0) > 0:
        c[f"p{e['creatorId']}_wards_placed"] += 1
    elif kind == "WARD_KILL" and e.get("killerId", 0) > 0:
        c[f"p{e['killerId']}_wards_killed"] += 1
    elif kind == "ITEM_PURCHASED":
        c[f"p{e['participantId']}_items_bought"] += 1


def _player_fields(pid, pf):
    """Flatten one player's frame: position, championStats and damageStats become their own columns."""
    out = {}
    for k, v in pf.items():
        if k == "participantId":
            continue
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"p{pid}_{k}.{k2}"] = v2
        else:
            out[f"p{pid}_{k}"] = v
    return out


def parse_game(path):
    """One raw timeline -> list of 16 row dicts (minutes 0 to 15), or None if the game ends before 15."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        t = json.load(f)
    frames = t["info"]["frames"]
    if len(frames) <= LAST_MINUTE or frames[-1]["timestamp"] < LAST_MINUTE * 60_000:
        return None

    events = sorted((e for fr in frames for e in fr["events"]), key=lambda e: e["timestamp"])
    winner = next((e.get("winningTeam") for e in events if e["type"] == "GAME_END"), None)
    match_id = Path(path).name.replace(".json.gz", "")

    counts = Counter({f"{name}_{s}": 0 for name in TOWERS.values() for s in ("down", "plates")})
    rows, i = [], 0
    for minute in range(LAST_MINUTE + 1):
        cut = frames[minute]["timestamp"]
        while i < len(events) and events[i]["timestamp"] <= cut:
            _count(events[i], counts)
            i += 1
        row = {"match_id": match_id, "minute": minute, "winner": winner}
        for pid, pf in frames[minute]["participantFrames"].items():
            row.update(_player_fields(int(pid), pf))
        row.update(counts)
        rows.append(row)
    return rows

def build_table(files, out_dir, chunk=2000):
    """Parse all games in parts of `chunk` files; each part saved as its own parquet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for start in range(0, len(files), chunk):
        part = out_dir / f"minutes_part_{start // chunk:02d}.parquet"
        if part.exists():
            continue
        games = []
        for path in files[start:start + chunk]:
            rows = parse_game(path)
            if rows is None:
                skipped += 1
                continue
            games.append(pd.DataFrame(rows))
        df = pd.concat(games, ignore_index=True)
        num = df.select_dtypes("number").columns
        df[num] = df[num].astype("float32")
        df.to_parquet(part)
        print(f"{part.name}: {df['match_id'].nunique()} games")
    return skipped


TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD",
         "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER"]
OUTER = [f"t{team}_{lane}_OUTER" for team in (100, 200) for lane in ("TOP", "MID", "BOT")]


def build_games(full, games_clean_csv, replays_csv, seed=156):
    """One row per game: 6 outer-tower targets at minute 15, source, tier, rank group, split."""
    at15 = full[full["minute"] == 15].set_index("match_id")
    games = at15[[f"{t}_down" for t in OUTER]].astype("int8")
    games.columns = [c.replace("_down", "_down15") for c in games.columns]
    games["winner"] = at15["winner"]

    ladder = pd.read_csv(games_clean_csv, usecols=["match.matchId", "ladder.tier"])
    ladder_tier = ladder["ladder.tier"].map(TIERS.index).groupby(ladder["match.matchId"]).mean().round()

    replays = pd.read_csv(replays_csv)
    replays.index = replays["file"].str.replace(".rofl", "", regex=False).str.replace("-", "_")
    replay_tier = replays["rank"].map(TIERS.index)

    games["source"] = np.where(games.index.isin(ladder_tier.index), "ladder",
                      np.where(games.index.isin(replay_tier.index), "replay", "unknown"))
    games["tier_index"] = ladder_tier.reindex(games.index).fillna(replay_tier.reindex(games.index))
    games["rank_group"] = pd.cut(games["tier_index"], [-1, 2, 5, 9], labels=["low", "mid", "high"])

    lad = games[games["source"] == "ladder"]
    ids = lad.index.to_numpy(dtype=object)
    groups = lad["rank_group"].astype(str).to_numpy(dtype=object)
    train, rest, _, g_rest = train_test_split(ids, groups, test_size=0.30, random_state=seed, stratify=groups)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=g_rest)
    games["split"] = "showcase"
    games.loc[train, "split"] = "train"
    games.loc[val, "split"] = "val"
    games.loc[test, "split"] = "test"
    return games.reset_index()

def direct_inputs(minutes, games, features, last_minute=5):
    """Minutes 0..last_minute of each game, in `games` order -> array (games, minutes, features)."""
    m = minutes[minutes["minute"] <= last_minute].set_index(["match_id", "minute"])
    idx = pd.MultiIndex.from_product([games["match_id"], range(last_minute + 1)], names=["match_id", "minute"])
    m = m.reindex(idx)[features]
    if m.isna().any().any():
        raise ValueError("a game is missing a minute or a feature")
    return m.to_numpy(dtype="float32").reshape(len(games), last_minute + 1, len(features))


def fit_scaler(X):
    """Mean and spread per feature, from training games only; a constant feature keeps spread 1."""
    flat = X.reshape(-1, X.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0)
    std[std == 0] = 1.0
    return mean, std

FALLABLE = [f"t{team}_{lane}_{kind}" for team in (100, 200)
            for lane in ("TOP", "MID", "BOT") for kind in ("OUTER", "INNER")]


def prerequisite(tower):
    """The tower that must be down before this one can fall (None for an outer tower)."""
    return tower.replace("_INNER", "_OUTER") if tower.endswith("_INNER") else None