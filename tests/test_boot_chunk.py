"""F12: the chunked bootstrap of pql.timed.boot_ratio_ci draws the same random stream as the unchunked original."""
import numpy as np

from pql import timed


def _orig(a, b, seed=20261203, n=10000):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ra = np.median(rng.choice(a, (n, len(a))), axis=1)
    rb = np.median(rng.choice(b, (n, len(b))), axis=1)
    r = ra / rb
    return float(np.median(a) / np.median(b)), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def test_chunked_equals_original(monkeypatch):
    rng = np.random.default_rng(1)
    for la, lb in ((5, 5), (61, 61), (3000, 3000), (7000, 6000)):
        a, b = rng.random(la) + 1, rng.random(lb) + 1
        assert timed.boot_ratio_ci(a, b) == _orig(a, b), (la, lb)
