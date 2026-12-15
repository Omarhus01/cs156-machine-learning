"""Parse raw match timelines into one row per game per minute (minutes 0 to 15)."""
import gzip
import json
from collections import Counter
from pathlib import Path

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
    return TOWERS[(e["position"]["x"], e["position"]["y"])]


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