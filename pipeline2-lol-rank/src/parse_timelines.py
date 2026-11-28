"""Turn the downloaded timelines into one table: one row per minute of each sampled player's game.

Run from pipeline2-lol-rank/:
    python src/parse_timelines.py
Reads:  data/raw/timelines/*.json.gz  and  ../pipeline1-lol-rank/data/processed/games_clean.csv + games_raw.csv
Writes: data/processed/timeline_minutes.parquet   (the full table, every field)
        data/processed/timeline_columns.csv        (one line per column, to choose features from)
"""
import gzip
import json
from collections import Counter
from pathlib import Path

import pandas as pd

P1 = Path(__file__).resolve().parents[2] / "pipeline1-lol-rank"
TIMELINES = Path("data/raw/timelines")
OUT = Path("data/processed")

# who each row is about: the sampled player from Assignment 1, with their label and game info
INFO_COLS = ["match.matchId", "puuid", "ladder.tier", "ladder.division", "ladder.server",
             "teamPosition", "championName", "win", "is_remake", "player_afk"]

# event fields that can point at a player
EVENT_ID_FIELDS = ["participantId", "killerId", "victimId", "creatorId"]


def flatten(d, prefix=""):
    """{'damageStats': {'totalDamageDone': 5}} -> {'damageStats.totalDamageDone': 5}"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def player_rows(timeline, pid):
    """One row per minute for the player in slot pid (1 to 5 blue team, 6 to 10 red team)."""
    team = range(1, 6) if pid <= 5 else range(6, 11)
    enemy = range(6, 11) if pid <= 5 else range(1, 6)

    rows = []
    for minute, frame in enumerate(timeline["info"]["frames"]):
        frames = frame["participantFrames"]
        row = {"minute": minute, "participantId": pid, "teamId": 100 if pid <= 5 else 200}
        row.update(flatten(frames[str(pid)]))

        # both teams' totals this minute
        for side, ids in (("team", team), ("enemy", enemy)):
            for stat in ("totalGold", "xp", "minionsKilled", "jungleMinionsKilled", "level"):
                row[f"{side}.{stat}"] = sum(frames[str(i)][stat] for i in ids)

        # how many times each event type involved this player during this minute
        counts = Counter()
        for ev in frame.get("events", []):
            for field in EVENT_ID_FIELDS:
                if ev.get(field) == pid:
                    counts[f"event.{ev['type']}.{field}"] += 1
            if pid in ev.get("assistingParticipantIds", []):
                counts[f"event.{ev['type']}.assist"] += 1
        row.update(counts)
        rows.append(row)
    return rows


def main():
    games = pd.read_csv(P1 / "data/processed/games_clean.csv", usecols=INFO_COLS, low_memory=False)
    games = games[INFO_COLS]  # keep this column order: match id first, puuid second
    # the player's slot in the game (1 to 10), saved in Assignment 1's raw table
    slots = pd.read_csv(P1 / "data/processed/games_raw.csv",
                        usecols=["match.matchId", "puuid", "participantId"], low_memory=False)
    games = games.merge(slots, on=["match.matchId", "puuid"], how="left")
    print(f"{len(games)} player-games from Assignment 1")

    parts, missing = [], 0  # one small table per game, joined at the end (saves memory)
    for i, g in enumerate(games.itertuples(index=False), 1):
        path = TIMELINES / f"{g[0]}.json.gz"
        if not path.exists():
            missing += 1
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            timeline = json.load(f)
        info = dict(zip(INFO_COLS, g))
        pid = int(g[-1])
        parts.append(pd.DataFrame([{**info, **row} for row in player_rows(timeline, pid)]))
        if i % 1000 == 0:
            print(f"{i}/{len(games)} games read")

    table = pd.concat(parts, ignore_index=True)
    event_cols = [c for c in table.columns if c.startswith("event.")]
    table[event_cols] = table[event_cols].fillna(0).astype("int16")  # no event that minute = 0

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT / "timeline_minutes.parquet", index=False)

    summary = pd.DataFrame({
        "column": table.columns,
        "type": [str(t) for t in table.dtypes],
        "share_nonzero": [(table[c] != 0).mean().round(3) for c in table.columns],
        "example": [table[c].iloc[len(table) // 2] for c in table.columns],
    })
    summary.to_csv(OUT / "timeline_columns.csv", index=False)

    print(f"\n{missing} games had no timeline file")
    print(f"table: {len(table)} rows (minutes) x {table.shape[1]} columns, "
          f"{table['match.matchId'].nunique()} games, {table['puuid'].nunique()} players")
    print(f"saved {OUT / 'timeline_minutes.parquet'} and {OUT / 'timeline_columns.csv'}")
    print("\nOne player's first 3 minutes, first 12 columns:")
    print(table.iloc[:3, :12].to_string())


if __name__ == "__main__":
    main()