"""Clean the timeline table and choose the model's inputs.

Run from pipeline2-lol-rank/ (needs internet once, for the champion types):
    python src/clean_timelines.py
Reads:  data/processed/timeline_minutes.parquet
Writes: data/processed/timeline_clean.parquet   (kept games, kept columns)
        data/processed/feature_columns.txt      (the columns the model gets as inputs)
        data/processed/champion_types.csv       (champion -> type, from Riot's Data Dragon)
"""
from pathlib import Path

import pandas as pd
import requests

DATA = Path("data/processed")

# kept in the table but never given to the model
INFO = ["match.matchId", "puuid", "ladder.tier", "ladder.division", "ladder.server",
        "teamPosition", "championName", "win", "teamId", "minute"]

# Summoner's Rift is mirrored around its centre; flipping red side makes both teams' base bottom left
MAP_X, MAP_Y = 14750, 14860  # (min + max) of the map in each direction


def champion_types():
    """Riot's own type for every champion: Marksman, Support, Tank, Mage, Assassin, Fighter."""
    version = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=20).json()[0]
    champs = requests.get(f"https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/champion.json",
                          timeout=20).json()["data"]
    # championName in match data is the champion's id (e.g. 'MonkeyKing' for Wukong); first tag = main type
    return pd.DataFrame({"championName": list(champs), "championType": [c["tags"][0] for c in champs.values()]})


def main():
    t = pd.read_parquet(DATA / "timeline_minutes.parquet")
    games_before = t.groupby(["match.matchId", "puuid"]).ngroups
    print(f"start: {len(t)} minutes, {games_before} player-games")

    # 1. remove broken games (Assignment 1 flags)
    t = t[~t["is_remake"] & ~t["player_afk"]].drop(columns=["is_remake", "player_afk"])
    games_after = t.groupby(["match.matchId", "puuid"]).ngroups
    print(f"removed {games_before - games_after} remake or AFK player-games, {games_after} left")

    # 2. add champion type, one yes/no column per type
    types = champion_types()
    types.to_csv(DATA / "champion_types.csv", index=False)
    lookup = dict(zip(types["championName"].str.lower(), types["championType"]))
    t["championType"] = t["championName"].str.lower().map(lookup).fillna("Unknown")  # ignore upper/lower case
    t = pd.concat([t, pd.get_dummies(t["championType"], prefix="type", dtype="int8")], axis=1)

    # 3. flip red side positions so 'my base' is always bottom left
    red = t["teamId"] == 200
    t.loc[red, "position.x"] = MAP_X - t.loc[red, "position.x"]
    t.loc[red, "position.y"] = MAP_Y - t.loc[red, "position.y"]

    # 4. choose inputs: drop champion stats, IDs, the slot number and columns that are always 0
    drop = [c for c in t.columns if c.startswith("championStats.")] + ["participantId", "championType"]
    t = t.drop(columns=drop)
    always_zero = [c for c in t.columns if c not in INFO and pd.api.types.is_numeric_dtype(t[c])
                   and (t[c] == 0).all()]
    t = t.drop(columns=always_zero)
    features = [c for c in t.columns if c not in INFO]

    t.to_parquet(DATA / "timeline_clean.parquet", index=False)
    (DATA / "feature_columns.txt").write_text("\n".join(features))

    print(f"dropped as always 0: {always_zero}")
    print(f"\n{len(features)} inputs for the model:")
    for c in features:
        print("  ", c)
    print("\nplayer-games per champion type:")
    one_row_per_game = t.drop_duplicates(["match.matchId", "puuid"])
    print(one_row_per_game[[c for c in t.columns if c.startswith("type_")]].sum().to_string())
    print(f"\nsaved {DATA / 'timeline_clean.parquet'}: {len(t)} minutes x {t.shape[1]} columns")


if __name__ == "__main__":
    main()