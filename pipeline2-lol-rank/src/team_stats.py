"""Turn each replay game's timeline into team differences per minute (blue minus red).

Run from pipeline2-lol-rank/:
    python src/team_stats.py
Reads:  data/raw/extra_match_ids.txt, data/raw/timelines/{matchId}.json.gz
Writes: data/processed/team_stats.csv
"""
import gzip
import json
from pathlib import Path

import pandas as pd

TIMELINES = Path("data/raw/timelines")
OUT = Path("data/processed/team_stats.csv")
MONSTERS = {"DRAGON": "dragons", "HORDE": "grubs", "RIFTHERALD": "heralds", "BARON_NASHOR": "barons"}
STATS = ["gold", "xp", "cs", "kills", "towers", "inhibitors", "dragons", "grubs", "heralds", "barons"]


def side(participant_id):
    return "blue" if 1 <= participant_id <= 5 else "red"


def other(s):
    return "red" if s == "blue" else "blue"


def game_rows(match_id):
    with gzip.open(TIMELINES / f"{match_id}.json.gz", "rt", encoding="utf-8") as f:
        frames = json.load(f)["info"]["frames"]
    events = [e for fr in frames for e in fr["events"]]

    rows = []
    for minute, fr in enumerate(frames):
        cutoff = minute * 60_000
        team = {s: dict.fromkeys(STATS, 0) for s in ("blue", "red")}

        for pid, p in fr["participantFrames"].items():
            t = team[side(int(pid))]
            t["gold"] += p["totalGold"]
            t["xp"] += p["xp"]
            t["cs"] += p["minionsKilled"] + p["jungleMinionsKilled"]

        for e in events:
            if e["timestamp"] > cutoff:
                continue
            if e["type"] == "CHAMPION_KILL":
                team[other(side(e["victimId"]))]["kills"] += 1
            elif e["type"] == "BUILDING_KILL":
                taker = "red" if e["teamId"] == 100 else "blue"   # teamId is the side that lost the building
                if e["buildingType"] == "TOWER_BUILDING":
                    team[taker]["towers"] += 1
                elif e["buildingType"] == "INHIBITOR_BUILDING":
                    team[taker]["inhibitors"] += 1
            elif e["type"] == "ELITE_MONSTER_KILL" and e.get("monsterType") in MONSTERS:
                tid = e.get("killerTeamId")
                taker = side(e["killerId"]) if tid is None else ("blue" if tid == 100 else "red")
                team[taker][MONSTERS[e["monsterType"]]] += 1

        row = {"game_id": match_id, "minute": minute}
        row.update({f"{k}_diff": team["blue"][k] - team["red"][k] for k in STATS})
        rows.append(row)
    return rows


def main():
    ids = Path("data/raw/extra_match_ids.txt").read_text().split()
    df = pd.DataFrame([r for m in ids for r in game_rows(m)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"{df['game_id'].nunique()} games, {len(df)} game-minutes")
    print("\nat minute 20:")
    print(df[df["minute"] == 20].drop(columns=["game_id", "minute"]).describe().T[["mean", "std", "min", "max"]].round(1))


if __name__ == "__main__":
    main()