"""Run every Pipeline 3 notebook in order, save their outputs in place, then run the tests.

From the pipeline3-lol-worldmodel folder:
    python run_all.py              # everything, starting from the raw timelines (notebook 01)
    python run_all.py --from 02    # skip rebuilding the minute table

Each notebook runs in its own fresh kernel, so memory is freed between notebooks.
A notebook is only overwritten after it finishes without an error.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NOTEBOOKS = sorted((HERE / "notebooks").glob("0*.ipynb"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", default="01", help="first notebook number to run, e.g. 02")
    args = parser.parse_args()

    times = []
    for path in NOTEBOOKS:
        if path.name[:2] < args.start:
            continue
        print(f"running {path.name} ...", flush=True)
        t0 = time.time()
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.write(nb, path)
        times.append((path.name, time.time() - t0))
        print(f"  done in {times[-1][1] / 60:.1f} min", flush=True)

    print("\nnotebook                         minutes")
    for name, seconds in times:
        print(f"{name:32s} {seconds / 60:6.1f}")
    print(f"{'total':32s} {sum(s for _, s in times) / 60:6.1f}\n")

    subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
