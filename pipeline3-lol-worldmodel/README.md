# Pipeline 3: a world model of League of Legends

CS156 Final Pipeline (Assignment 3). The question: can a model that has only learned to predict **the next minute** of a League game play the game forward from minute 5 to minute 15, and does that predict which of the 6 outer towers are down at minute 15 as well as a model trained on that exact question?

Two kinds of model are trained on the same 18,541 ranked games (real Riot match timelines, one snapshot per minute):

1. **Direct models** read minutes 0 to 5 and output the 6 tower chances in one step (LSTM, Transformer).
2. **World models** learn minute t → minute t+1. On a test game they get the real minutes 0 to 5, imagine minutes 6 to 15 one at a time, 100 times, and the tower chances come from those 100 imagined futures (VAR, Transformer world model, + scheduled sampling, + rank input, + team swap).

Because it learned how a game moves, only the world model can answer what-ifs: change one thing at minute 5 and play the game forward again.

## Main results

Test games (2,765, never used before the final scoring). Higher AUC is better; lower Brier, log loss and count error are better. Count error = average gap between the expected and the real number of outer towers down per game.

| model | AUC | Brier | log loss | count error |
|---|---|---|---|---|
| Base rate | 0.500 | 0.177 | 0.538 | 0.840 |
| LSTM direct | 0.735 | 0.152 | 0.472 | 0.768 |
| Transformer direct | 0.735 | 0.152 | 0.472 | 0.766 |
| Transformer direct + team swap | 0.740 | 0.151 | 0.468 | 0.762 |
| VAR world model | 0.740 | 0.164 | 0.510 | 0.848 |
| Transformer world model | 0.726 | 0.155 | 0.483 | 0.766 |
| + scheduled sampling | 0.730 | 0.153 | 0.475 | 0.765 |
| + scheduled sampling, summed hazard | 0.737 | 0.152 | 0.473 | 0.763 |
| + scheduled sampling + team swap, summed hazard | **0.742** | 0.151 | 0.470 | 0.767 |
| + rank input | 0.722 | 0.156 | 0.484 | 0.773 |

- With summed hazards, the world model **ties** the direct model on every score (all 95% paired bootstrap ranges cross 0), with and without team swap.
- What-ifs (world model, test games, towers per 100 games in blue's favour): one plate taken off the red bot outer +19.0, blue first dragon at minute 7 +13.3, bot lane +1,000 gold +8.8, blue jungler 2 levels behind -12.7. Every effect grows with rank.

## Folders

```
src/                 data parsing, models, rollout, scoring, team swap (imported by the notebooks)
tests/               18 pytest tests (no peeking past minute 5, causal mask, rollout rules, mirror, targets)
notebooks/           01 to 08, run in order
data/processed/      game table, saved models, predictions and result tables
figures/             every figure the notebooks save, plus the pipeline diagram
run_all.py           runs every notebook in order, then the tests
```

## Notebooks, in order

| notebook | what it does |
|---|---|
| `01_data` | reads the raw timelines, builds the minute table (16 minutes x 150 inputs per game), the game table, the split |
| `02_direct_models` | base rate, LSTM direct, Transformer direct, learning curve |
| `03_world_models` | VAR world model, tower hazard, Transformer world model, scheduled sampling, rank input (validation) |
| `04_rollouts_and_results` | all models on the test games, bootstrap, summed hazard check, calibration |
| `05_team_swap` | mirrored games, both models retrained with team swap, symmetry gap |
| `06_what_ifs` | four changes at minute 5 (dragon at 7) re-rolled on every test game, rank swap |
| `07_rank_groups` | real tower rates, scores and what-ifs by rank group |
| `08_figures` | fan chart, drift chart, error analysis |

| src module | what it holds |
|---|---|
| `data.py` | timeline parser, tower matching, minute table, game table and split, model inputs, scaler |
| `models.py` | LSTM and Transformer direct, VAR + logistic tower hazard, Transformer world model and its loss, training loops, scheduled sampling |
| `rollout.py` | the rollout loop and its game rules, summed hazard |
| `evaluate.py` | AUC, Brier, log loss, count error, paired bootstrap, calibration (ECE, reliability, temperature scaling) |
| `augment.py` | team swap: players, team and tower columns swapped, positions mirrored across the map's diagonal |

## Data

The raw data is 19,194 match timelines (`.json.gz`) pulled from the Riot API for Assignment 2 by `pipeline2-lol-rank/src/pull_timelines.py`. Notebook 01 reads them from `pipeline2-lol-rank/data/raw/timelines/`. They are not in git (Riot data, about 19,000 files), and nothing in this pipeline calls the API. Without them, start from notebook 02 (`python run_all.py --from 02`): the minute table notebook 01 builds, `data/processed/minutes_features.parquet` (28 MB, the 150 chosen inputs), is in git. The full 587-column table it comes from is not.

## Setup

Python 3.14 on Windows, CPU only. From the repo folder (`cs156-machine-learning/`):

**Windows (PowerShell)**
```
python -m venv venv
venv\Scripts\Activate.ps1
cd pipeline3-lol-worldmodel
pip install -r requirements.txt
```

**Mac (Terminal)**
```
python3 -m venv venv
source venv/bin/activate
cd pipeline3-lol-worldmodel
pip install -r requirements.txt
```

## Run everything (one command)

From `pipeline3-lol-worldmodel/`:

```
python run_all.py
```

This runs notebooks 01 to 08 in order, each in a fresh kernel, saves their outputs in place, prints how long each took, and runs the tests. `python run_all.py --from 02` skips rebuilding the minute table. The tests alone: `python -m pytest tests -v`.

Every split, model and rollout uses seed 156. Notebooks 02, 03 and 05 retrain and overwrite the saved models; on the same machine the numbers reproduce exactly (notebook 05 reproduces notebook 04's predictions to the last digit).

## Run times

Measured on a laptop CPU (no GPU), from the notebook outputs:

| step | time |
|---|---|
| Transformer world model, teacher forcing | 126 s |
| scheduled sampling fine-tune (10 passes) | 67 s |
| Transformer world model with rank input | 132 s |
| Transformer direct + team swap | 122 s |
| world model + team swap: teacher forcing / scheduled sampling | 531 s / 272 s |
| rollout of all test games, 100 futures each: VAR / Transformer world model | 55 s / 139 to 163 s |
| bootstrap, 7 models x 1,000 resamples | 119 s |
| what-ifs: one change re-rolled on all test games | 125 to 137 s |

The world model rollout handles 2,765 games x 100 futures = 276,500 imagined games per run, 50 games (5,000 futures) per batch.
