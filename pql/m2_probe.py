"""Repair attempt 20 development probes (prereg/M2.md F7; tuning data only, never sealed).

copies(cell, m): m disjoint, detector-renamed, physically materialised copies of a tuning cell (columns stacked, the
support's detector sets shifted by i * n), so that W1 calls keep every request inside one component while the call's
size, distinct-column count and working set grow m-fold. Labelled scaling diagnostics, not headline cells.
"""
import numpy as np

from pql import m2_cells, split_guard
from pql.cells import Cell
from pql.d1 import load

TUNING_PROBES = {"S3T": "stim:S3T_p0.001"}  # d = 21, r = 21, SI1000 p = 0.001, K = 1e6, seed 2190 (F7, tuning)


def copies(cell, m):
    n = cell.n
    cols = np.empty((m * n, cell.cols.shape[1]), np.uint64)
    for i in range(m):
        cols[i * n:(i + 1) * n] = cell.cols  # materialised: each copy has its own memory
    sup = [tuple(int(d) + i * n for d in s) for i in range(m) for s in cell.support]
    return Cell(name=f"{cell.name}x{m}", cols=cols, k=cell.k, n=m * n, support=sup, raw=None,
                meta=dict(cell.meta or {}, copies=m, base=cell.name))


def shots(cell, m):
    """m physically materialised copies of the shot axis (K -> m K; needs K % 64 == 0): the same requests over m times
    wider columns (scaling diagnostic of the W regime only)."""
    assert cell.k % 64 == 0
    return Cell(name=f"{cell.name}k{m}", cols=np.ascontiguousarray(np.tile(cell.cols, (1, m))), k=cell.k * m, n=cell.n,
                support=cell.support, raw=None, meta=dict(cell.meta or {}, shot_copies=m, base=cell.name))


def load_dev(name):
    """A development cell by name: an M2 tuning name (never sealed), 'S3T', or '<tuning name>x<m>'."""
    km = 1
    if "k" in name and name.rsplit("k", 1)[1].isdigit() and name.rsplit("k", 1)[0] in m2_cells.SPECS:
        name, km = name.rsplit("k", 1)[0], int(name.rsplit("k", 1)[1])
    base, m = (name.rsplit("x", 1) + ["1"])[:2] if "x" in name and name.rsplit("x", 1)[1].isdigit() else (name, "1")
    if base in m2_cells.SEALED:
        raise PermissionError(f"{base} is sealed: repair-20 development uses tuning data only (prereg/M2.md F7)")
    spec = TUNING_PROBES.get(base) or m2_cells.SPECS[base]
    if spec.split(":", 1)[1].startswith(split_guard.SEALED_STIM):
        raise PermissionError(spec)
    cell = load(spec)
    cell.name = m2_cells.cell_name(base, cell.name) if base in m2_cells.SPECS else base
    cell = copies(cell, int(m)) if int(m) > 1 else cell
    return shots(cell, km) if km > 1 else cell
