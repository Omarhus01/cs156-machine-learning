"""Pull the minute-by-minute timeline for every game in pipeline1's games_clean.csv.

Run from pipeline2-lol-rank/, one process per host:
    python src/pull_timelines.py --host europe --max 5     (test)
    python src/pull_timelines.py --host europe             (full)
Safe to stop and rerun: saved games are skipped.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd

P1 = Path(__file__).resolve().parents[2] / "pipeline1-lol-rank"
sys.path.insert(0, str(P1 / "src"))
from config import SERVERS  # noqa: E402  platform -> host, from pipeline1
from riot_client import get  # noqa: E402  rate limit + retries, from pipeline1

RAW = Path("data/raw")
OUT = RAW / "timelines"
EXTRA = RAW / "extra_match_ids.txt"  # optional: friends' games, one ID per line


def match_ids(host):
    ids = pd.read_csv(P1 / "data/processed/games_clean.csv", usecols=["match.matchId"])["match.matchId"].tolist()
    if EXTRA.exists():
        ids += [line.strip().replace("-", "_") for line in EXTRA.read_text().splitlines() if line.strip()]
    ids = list(dict.fromkeys(ids))  # unique, keep order
    return [m for m in ids if SERVERS.get(m.split("_")[0].lower()) == host]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["europe", "americas", "asia"])
    ap.add_argument("--max", type=int, default=None, help="stop after N games (testing)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    missing_path = RAW / f"timelines_missing_{args.host}.txt"
    missing = set(missing_path.read_text().split()) if missing_path.exists() else set()

    todo = [m for m in match_ids(args.host)
            if m not in missing and not (OUT / f"{m}.json.gz").exists()][: args.max]
    print(f"{args.host}: {len(todo)} games to pull")

    start = time.time()
    for i, m in enumerate(todo, 1):
        data = get(args.host, f"/lol/match/v5/matches/{m}/timeline")
        if data is None:
            with open(missing_path, "a") as f:
                f.write(m + "\n")
        else:
            with gzip.open(OUT / f"{m}.json.gz", "wt", encoding="utf-8") as f:
                json.dump(data, f)
        if i % 50 == 0 or i == len(todo):
            mins = (time.time() - start) / 60
            left = mins / i * (len(todo) - i)
            print(f"{i}/{len(todo)} done, {mins:.0f} min so far, ~{left:.0f} min left")

    if args.max:  # test run: show what one file holds
        saved = sorted(OUT.glob("*.json.gz"))
        if saved:
            with gzip.open(saved[0], "rt", encoding="utf-8") as f:
                t = json.load(f)
            frames = t["info"]["frames"]
            print(f"\n{saved[0].name}: {saved[0].stat().st_size / 1024:.0f} KB, {len(frames)} minutes")
            print("per-player fields:", list(frames[1]["participantFrames"]["1"].keys()))
        print("missing:", missing_path.read_text().split() if missing_path.exists() else "none")


if __name__ == "__main__":
    main()