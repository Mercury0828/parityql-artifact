"""DIAGNOSTIC (Phase-0 ladder rung 1, pre-registered in derisk/PREREG.md amendment A2): per-mask-word cost of the B2
kernel as a function of mask weight, block size and popcount kernel, on one cell's columns. If the cost per mask
barely grows with weight, reads/XORs are not the bottleneck and single-parent read savings cannot become time.
Usage: python -m pql.diag_cost <cell-spec> [n_masks] [reps]"""
import random
import sys

import numpy as np

from pql import engine
from pql.d1 import load


def main(spec, n_masks=20000, reps=3):
    n_masks, reps = int(n_masks), int(reps)
    cell = load(spec)
    rnd = random.Random(7)
    words = cell.cols.shape[1]
    print(f"cell {cell.name} K={cell.k} N={cell.n} words={words}")
    for bw in (64, 256, 1024, 4096):
        for kern in (0, 1):
            row = []
            for w in (1, 2, 3, 4, 6):
                masks = [tuple(sorted(rnd.sample(range(cell.n), w))) for _ in range(n_masks)]
                pl = engine.no_sharing_plan(masks)
                ts = [engine.run(cell.cols, cell.k, pl, bw, 1, kernel=kern)[2] for _ in range(reps + 1)][1:]
                row.append(f"w{w}:{np.median(ts) / (n_masks * words) * 1e9:.3f}")
            print(f"block {bw:5d} kernel {kern}: ns per mask-word  " + "  ".join(row), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
