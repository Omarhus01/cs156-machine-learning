"""Screenshots from League replays, labeled with which team won (Riot API).
Each moment is saved twice: plain/ (scoreboard off) and scoreboard/ (scoreboard on).

Setup once:
  - game.cfg: EnableReplayApi=1 under [General]
  - In game, Settings > Video > Window Mode: Borderless
  - pip install mss pillow

Run from pipeline2-lol-rank/ with the League client open.
One replay (press Watch in the client first, then run):
    python src/capture_replays.py --game-id EUN1-4030818893 --rank GOLD --source own
Every replay in replays.csv (columns file,rank,source; the script opens each one through the client):
    python src/capture_replays.py --batch data/raw/replays.csv
Don't touch the mouse or switch windows while it runs.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import mss
import requests
import urllib3
from PIL import Image

P1 = Path(__file__).resolve().parents[2] / "pipeline1-lol-rank"
sys.path.insert(0, str(P1 / "src"))
from config import SERVERS  # noqa: E402  platform -> host, from pipeline1
from riot_client import get as riot_get  # noqa: E402  Riot API with your .env key

urllib3.disable_warnings()  # the local game APIs use self-signed certificates
Screen = getattr(mss, "MSS", None) or mss.mss  # newer mss renamed the class
GAME = "https://127.0.0.1:2999"
FRAMES = Path("data/raw/frames")
LABELS = FRAMES / "labels.csv"
FIRST, LAST, STEP = 3 * 60, 99 * 60, 30  # seconds: every 30 s from minute 3 to 1 min before the end

# hide anything that is not in a normal game screen: chat, announcements, replay controls
HIDE = {"interfaceChat": False, "interfaceAnnounce": False,
        "interfaceReplay": False, "interfaceTimeline": False}


def game_get(path):
    r = requests.get(f"{GAME}/{path}", verify=False, timeout=5)
    r.raise_for_status()
    return r.json()


def game_post(path, body, tries=3):
    """POST to the game; if the game is slow to answer, wait and try again."""
    for attempt in range(tries):
        try:
            r = requests.post(f"{GAME}/{path}", json=body, verify=False, timeout=15)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(5)


def split_id(text):
    """'EUN1-4030818893.rofl' -> ('EUN1', '4030818893')"""
    platform, number = text.replace(".rofl", "").strip().split("-")
    return platform.upper(), number


def match_info(platform, number):
    """(blue_win, patch) from the Riot API: blue_win is 1 if blue team (teamId 100) won.
    Returns (None, None) if the API has no record."""
    host = SERVERS[platform.lower()]
    match = riot_get(host, f"/lol/match/v5/matches/{platform}_{number}")
    if match is None:
        return None, None
    blue_win = int(next(t["win"] for t in match["info"]["teams"] if t["teamId"] == 100))
    patch = ".".join(match["info"]["gameVersion"].split(".")[:2])  # '16.23.841.8428' -> '16.23'
    return blue_win, patch


def wait_for_replay(timeout=240):
    start = time.time()
    while time.time() - start < timeout:
        try:
            p = game_get("replay/playback")
            if p.get("length", 0) > 0:
                return p
        except requests.RequestException:
            pass
        time.sleep(3)
    return None


def capture(platform, number, rank, source, label):
    p = wait_for_replay()
    if p is None:
        print(f"{number}: replay didn't open. Check EnableReplayApi=1 in game.cfg.")
        return 0
    time.sleep(10)  # let the game finish loading

    end = min(LAST, p["length"] - 60)
    times = list(range(FIRST, int(end) + 1, STEP))
    if not times:
        print(f"{number}: game too short ({p['length'] / 60:.0f} min), skipped")
        return 0

    plain_dir = FRAMES / "plain" / number
    board_dir = FRAMES / "scoreboard" / number
    plain_dir.mkdir(parents=True, exist_ok=True)
    board_dir.mkdir(parents=True, exist_ok=True)
    rows = []  # written to labels.csv only after the whole game is captured
    with Screen() as screen:
        mon = screen.monitors[1]
        for t in times:
            # jump, play 2 s so the screen settles, then pause
            game_post("replay/playback", {"time": t, "paused": False})
            game_post("replay/render", {**HIDE, "interfaceScoreboard": False})
            time.sleep(2)
            game_post("replay/playback", {"paused": True})
            time.sleep(1)
            name = f"{number}_t{t:04d}.jpg"
            shot = screen.grab(mon)  # 1: scoreboard off
            Image.frombytes("RGB", shot.size, shot.rgb).save(plain_dir / name, quality=95)
            game_post("replay/render", {"interfaceScoreboard": True})
            time.sleep(1)
            shot = screen.grab(mon)  # 2: scoreboard on, same moment
            Image.frombytes("RGB", shot.size, shot.rgb).save(board_dir / name, quality=95)
            rows.append([f"{platform}_{number}", t, label, rank, source,
                         f"plain/{number}/{name}", f"scoreboard/{number}/{name}"])
        game_post("replay/render", {"interfaceScoreboard": False})

    new_file = not LABELS.exists()
    with open(LABELS, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["game_id", "time_s", "blue_win", "rank", "source",
                        "file_plain", "file_scoreboard"])
        w.writerows(rows)
    print(f"{number}: saved {len(times)} moments x 2 screenshots, blue_win={label}")
    return len(times)


def launch(number, league_dir):
    """Ask the League client to open a replay file from the replays folder."""
    lock = Path(league_dir) / "lockfile"
    if not lock.exists():
        print(f"No lockfile at {lock}. Open the League client, or fix --league-dir.")
        return False
    _, _, port, password, _ = lock.read_text().split(":")
    r = requests.post(
        f"https://127.0.0.1:{port}/lol-replays/v1/rofls/{number}/watch",
        json={"componentType": "replay-button_match-history"},
        auth=("riot", password), verify=False, timeout=10,
    )
    if r.status_code >= 400:
        print(f"{number}: client refused to open it ({r.status_code} {r.text[:150]})")
        return False
    return True


def close_game():
    subprocess.run(["taskkill", "/IM", "League of Legends.exe", "/F"], capture_output=True)
    time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-id", help="one replay, already opened with Watch, e.g. EUN1-4030818893")
    ap.add_argument("--rank", help="rank of the game, e.g. GOLD")
    ap.add_argument("--source", default="own", help="own, friend, ...")
    ap.add_argument("--batch", help="csv with columns file,rank (source optional)")
    ap.add_argument("--league-dir", default="D:/Riot Games/League of Legends")
    ap.add_argument("--patch", default="16.23", help="patch your game is on; older replays are skipped")
    args = ap.parse_args()

    if args.batch:
        done = set()
        if LABELS.exists():
            with open(LABELS) as f:
                done = {r["game_id"] for r in csv.DictReader(f)}
        with open(args.batch) as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            platform, number = split_id(row["file"])
            if f"{platform}_{number}" in done:
                print(f"{number}: already captured, skipped")
                continue
            label, patch = match_info(platform, number)
            if label is None:
                print(f"{number}: no match record in the Riot API, skipped")
                continue
            if patch != args.patch:
                print(f"{number}: recorded on patch {patch}, game is on {args.patch}, skipped")
                continue
            if launch(number, args.league_dir):
                try:
                    capture(platform, number, row["rank"], row.get("source") or "friend", label)
                except requests.RequestException as e:
                    print(f"{number}: the game stopped answering ({type(e).__name__}), "
                          "nothing saved for it; rerun later to try again")
                close_game()
    else:
        if not (args.game_id and args.rank):
            ap.error("give --game-id and --rank, or --batch")
        platform, number = split_id(args.game_id)
        label, patch = match_info(platform, number)
        if label is None:
            print(f"{number}: no match record in the Riot API")
            return
        capture(platform, number, args.rank, args.source, label)


if __name__ == "__main__":
    main()