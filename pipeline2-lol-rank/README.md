# Pipeline 2: League of Legends rank and win prediction

CS156 Assignment 2. This pipeline extends Assignment 1 (`pipeline1-lol-rank/`) with two models:

1. **Rank model:** an LSTM reads a player's game minute by minute from Riot's timeline data and predicts their rank (Iron to Challenger). It uses gameplay only, with no season win rate, which fixes the leakage in Assignment 1.
2. **Win model:** MobileNetV2, pretrained on ImageNet, looks at replay screenshots and predicts which team wins. I compare the full screen, the scoreboard and the minimap, frozen and fine-tuned, and then compare screenshots against the actual team stats at the same minute.

## Main results

| model | test set | result |
|---|---|---|
| Assignment 1 forest, gameplay only | 273 players | 63.0% within one tier, 18.7% exact |
| Rank LSTM, gameplay only | same 273 players | 83.2% within one tier, 46.2% exact |
| Win model, fine-tuned minimap | 114 games, 5-fold | AUC 0.669 (0.771 at minutes 20 to 24) |
| Win model, team stats | same 114 games, same folds | AUC 0.792 (0.881 at minutes 20 to 24) |

## Folders

```
src/                     scripts that build the data (run once, from this folder)
notebooks/               load the results, run the models, show the figures
data/processed/          small tables in git; large files rebuilt by the scripts
data/raw/                downloads and screenshots (not in git, except replays.csv)
figures/                 every figure the notebooks save
```

## Notebooks, in order

| notebook | what it does |
|---|---|
| `01_ingest_timelines` | checks the timeline table built by the pull and parse scripts |
| `02_clean_timelines` | shows what cleaning removed and changed |
| `03_timeline_model` | rank models: snapshot forest, LSTM, attention LSTM, PCA of the LSTM's memory, minutes to rank |
| `04_screenshot_data` | checks the replay screenshots: counts, samples, game lengths |
| `05_screenshot_model` | frozen MobileNetV2 with nested cross-validation, AUC by minute and rank, Grad-CAM, masking test, CNN-LSTM |
| `06_fine_tuning` | fine-tunes the top MobileNetV2 blocks on the minimap, bootstrap of the gain |
| `07_numbers_vs_screenshots` | team stats vs screenshots vs both, bootstrap of the gaps |

Run them in this order. 05 saves predictions that 06 and 07 read, and 06 saves predictions that 07 reads.

## Setup

I ran everything with Python 3.14 on Windows. From the repo folder (`cs156-machine-learning/`):

**Windows (PowerShell)**
```
python -m venv venv
venv\Scripts\Activate.ps1
cd pipeline2-lol-rank
pip install -r requirements.txt
```

**Mac (Terminal)**
```
python3 -m venv venv
source venv/bin/activate
cd pipeline2-lol-rank
pip install -r requirements.txt
```

On a Mac, use `python3` wherever the commands below say `python`, unless the venv is active, in which case `python` works too.

The Riot API key goes in `.env` as `RIOT_API_KEY=...`. It is not in git, and a development key expires every 24 hours.

## Rebuilding the data that is not in git

Run every command from `pipeline2-lol-rank/`. The commands are the same on Windows and Mac except where noted.

**Timelines for the rank model.** These use the games from Assignment 1, so `pipeline1-lol-rank/data/processed/games_clean.csv` has to exist.

```
python src/pull_timelines.py --host europe
python src/pull_timelines.py --host americas
python src/pull_timelines.py --host asia
python src/parse_timelines.py
python src/clean_timelines.py
```

The pull makes one API call per game (about 19,000) and can be stopped and resumed.

**Replay screenshots for the win model (Windows only).** `capture_replays.py` closes the game between replays with the Windows `taskkill` command, so this step runs on Windows as written. Every other step works on both. The replays are listed in `data/raw/replays.csv`. Replays only play on the current patch, and the client allows 10 downloads per hour.

1. In `League of Legends/Config/game.cfg`, set `EnableReplayApi=1` under `[General]`, and set the game to Borderless window mode.
2. Download each replay in the League client.
3. With the client open, run:
   ```
   python src/capture_replays.py --league-dir "D:/Riot Games/League of Legends"
   ```
   Change the folder to wherever League is installed. The script opens each replay, takes a screenshot every 30 seconds from minute 3 (once with the scoreboard hidden and once with it shown), and writes `data/raw/frames/labels.csv`.
4. Make the 224 × 224 versions (plain, scoreboard and minimap crop). This step works on both:
   ```
   python src/shrink_frames.py
   ```

**Team stats for the replay games.** This writes the 114 match IDs to a file, pulls their timelines and turns them into team differences per minute.

Windows (PowerShell):
```
python -c "import pandas as pd; ids = pd.read_csv('data/raw/frames/labels.csv')['game_id'].unique(); open('data/raw/extra_match_ids.txt', 'w').write('\n'.join(ids))"
python src/pull_timelines.py --host europe
python src/team_stats.py
```

Mac (Terminal):
```
python3 -c "import pandas as pd; ids = pd.read_csv('data/raw/frames/labels.csv')['game_id'].unique(); open('data/raw/extra_match_ids.txt', 'w').write('\n'.join(ids))"
python3 src/pull_timelines.py --host europe
python3 src/team_stats.py
```

The large files the notebooks write (`features_*.npy`, `frames224/`) are rebuilt the first time notebooks 05 and 06 run.