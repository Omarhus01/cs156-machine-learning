"""Shrink the replay screenshots to 224 x 224 for the screenshot model.

Run from pipeline2-lol-rank/:
    python src/shrink_frames.py
Reads:  data/raw/frames/plain/, data/raw/frames/scoreboard/, data/raw/frames/labels.csv
Writes: data/processed/frames224/plain/, scoreboard/, minimap/ and labels.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw/frames")
OUT = Path("data/processed/frames224")
SIZE = (224, 224)
FPS_BOX = (1740, 0, 1920, 22)       # replay-only FPS counter, top right: blacked out
MINIMAP_BOX = (1650, 805, 1915, 1075)  # minimap corner, bottom right


def shrink(src, dst, crop=None):
    img = Image.open(src).convert("RGB")
    img.paste((0, 0, 0), FPS_BOX)
    if crop:
        img = img.crop(crop)
    img = img.resize(SIZE, Image.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=90)
    return np.asarray(img).mean()  # brightness, to catch black loading frames


def main():
    labels = pd.read_csv(RAW / "labels.csv")
    print(f"{len(labels)} moments from {labels['game_id'].nunique()} games")
    dark = []
    for i, row in enumerate(labels.itertuples(index=False), 1):
        name = Path(row.file_plain).name
        game = Path(row.file_plain).parent.name
        b = shrink(RAW / row.file_plain, OUT / "plain" / game / name)
        shrink(RAW / row.file_scoreboard, OUT / "scoreboard" / game / name)
        shrink(RAW / row.file_plain, OUT / "minimap" / game / name, crop=MINIMAP_BOX)
        if b < 15:
            dark.append(row.file_plain)
        if i % 1000 == 0:
            print(f"{i}/{len(labels)} moments done")

    out = labels.copy()
    out["file"] = [f"{Path(f).parent.name}/{Path(f).name}" for f in labels["file_plain"]]
    out = out.drop(columns=["file_plain", "file_scoreboard"])
    out.to_csv(OUT / "labels.csv", index=False)

    print(f"\nsaved {len(out)} moments x 3 versions to {OUT}")
    print(f"near-black screenshots (loading frames?): {len(dark)}")
    for f in dark[:10]:
        print("  ", f)

if __name__ == "__main__":
    main()