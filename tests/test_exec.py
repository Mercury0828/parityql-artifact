"""D3 bit-exactness tests and negative controls (guide §7a D3, §3c)."""
import itertools
import random

import numpy as np
import pytest

from pql import engine, layout, ref
from pql.plan import greedy


def make_data(k, n, p, seed):
    rng = np.random.default_rng(seed)
    x = rng.random((k, n)) < p
    nb = (n + 7) // 8
    raw = np.packbits(x, axis=1, bitorder="little")[:, :nb]
    cols = layout.bool_to_columns(x)
    return x, raw, cols


def make_masks(n, seed, n_edges=60):
    rnd = random.Random(seed)
    sup = set()
    while len(sup) < n_edges:
        w = rnd.choice([1, 2, 2, 3, 4, 4])
        sup.add(tuple(sorted(rnd.sample(range(n), w))))
    reqs = set()
    for s in sup:
        for r in range(1, len(s) + 1):
            reqs.update(itertools.combinations(s, r))
    return sorted(reqs, key=lambda y: (len(y), y))


@pytest.mark.parametrize("k", [1, 63, 64, 65, 1000, 64 * 37 + 5])
@pytest.mark.parametrize("bw", [1, 3, 16])
def test_plans_match_reference(k, bw):
    n = 23
    x, raw, cols = make_data(k, n, 0.3, k * 7 + bw)
    masks = make_masks(n, k)
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    b2 = engine.no_sharing_plan(masks)
    for mode in (0, 1):
        for kern in (0, 1):
            for th in (1, 3):
                got, _, _ = engine.run(cols, k, b2, block_words=bw, threads=th, mode=mode, kernel=kern)
                assert np.array_equal(got.astype(np.int64), want)
    kept = greedy.greedy(masks, beta=8)
    pq = greedy.build_plan(masks, kept)
    engine.validate(pq)
    for kern in (0, 1):
        for th in (1, 4):
            got, _, _ = engine.run(cols, k, pq, block_words=bw, threads=th, mode=0, kernel=kern)
            assert np.array_equal(got.astype(np.int64), want)


def test_flipped_bit_changes_exactly_masks_with_detector():
    k, n = 2000, 19
    x, raw, cols = make_data(k, n, 0.2, 5)
    masks = make_masks(n, 9)
    pq = greedy.build_plan(masks, greedy.greedy(masks, 6))
    base, _, _ = engine.run(cols, k, pq, block_words=4, threads=2)
    x2 = x.copy()
    shot, det = 777, 11
    x2[shot, det] ^= True
    cols2 = layout.bool_to_columns(x2)
    got, _, _ = engine.run(cols2, k, pq, block_words=4, threads=2)
    changed = {masks[i] for i in np.nonzero(got != base)[0]}
    assert changed == {y for y in masks if det in y}


def test_padding_bits_not_counted():
    k, n = 70, 5
    x, raw, cols = make_data(k, n, 0.5, 1)
    cols = cols.copy()
    cols[:, -1] |= np.uint64(~((1 << (k % 64)) - 1) & 0xFFFFFFFFFFFFFFFF)  # garbage in padding bits
    masks = [(0,), (1, 2), (0, 3, 4)]
    want, _ = ref.odd_counts_from_b8(np.packbits(x, axis=1, bitorder="little")[:, :1], n, masks)
    got, _, _ = engine.run(cols, k, engine.no_sharing_plan(masks), block_words=1)
    assert np.array_equal(got.astype(np.int64), want)


def test_kept_but_unused_column_and_empty_plan():
    k, n = 5000, 17
    x, raw, cols = make_data(k, n, 0.3, 3)
    masks = make_masks(n, 4)
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    pl = engine.no_sharing_plan(masks)
    pl.keep = pl.keep.copy()
    pl.keep[len(masks) - 1] = 0  # keep a column nobody reads
    pl.n_slots = 1
    got, _, _ = engine.run(cols, k, pl, block_words=8, threads=2)
    assert np.array_equal(got.astype(np.int64), want)
    empty = greedy.build_plan(masks, [])
    got2, _, _ = engine.run(cols, k, empty, block_words=8, threads=2)
    assert np.array_equal(got2.astype(np.int64), want)


def test_weighted_planes_match_reference():
    k, n = 3000, 11
    x, raw, cols = make_data(k, n, 0.3, 8)
    masks = make_masks(n, 2, n_edges=15)
    rng = np.random.default_rng(0)
    R = 3
    wts = rng.multinomial(k, [1.0 / k] * k, size=R)  # bootstrap multiplicities
    P = int(wts.max()).bit_length()
    planes = np.zeros((R, P, (k + 63) // 64), np.uint64)
    for r in range(R):
        for p in range(P):
            planes[r, p] = layout.bool_to_columns(((wts[r] >> p) & 1).astype(bool)[:, None])[0]
    _, want = ref.odd_counts_from_b8(raw, n, masks, weights=wts)
    for pl in (engine.no_sharing_plan(masks), greedy.build_plan(masks, greedy.greedy(masks, 4))):
        _, got, _ = engine.run(cols, k, pl, block_words=5, threads=2, planes=planes)
        assert np.array_equal(got.astype(np.int64), want)


def test_and_moments():
    k, n = 999, 9
    x, raw, cols = make_data(k, n, 0.4, 12)
    masks = [(0, 1), (2, 3, 4), (5,), (1, 6, 7, 8)]
    got, _, _ = engine.run(cols, k, engine.no_sharing_plan(masks), block_words=2, op=1)
    want = [int(np.all(x[:, list(y)], axis=1).sum()) for y in masks]
    assert got.tolist() == want


def test_greedy_vs_exact_f_small():
    # (1 - 1/e) check of the single-parent greedy on f only (a test of the implementation)
    rnd = random.Random(0)
    for t in range(30):
        n = 9
        masks = make_masks(n, 100 + t, n_edges=8)
        ch = greedy.children_index(masks)
        cand = list(ch)
        if len(cand) > 14:
            cand = cand[:14]
        beta = rnd.choice([1, 2, 3])
        g = greedy.f_value(greedy.greedy(masks, beta), masks)
        opt = max(greedy.f_value(c, masks) for r in range(beta + 1) for c in itertools.combinations(list(ch), min(r, len(ch))))
        assert g >= (1 - 1 / np.e) * opt - 1e-9


def test_paar_plan_exact():
    from pql.plan import paar
    k, n = 3000, 21
    x, raw, cols = make_data(k, n, 0.3, 21)
    masks = make_masks(n, 33)
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    for beta in (0, 3, 50):
        pl = paar.build_plan(masks, beta)
        engine.validate(pl)
        got, _, _ = engine.run(cols, k, pl, block_words=7, threads=3)
        nint = pl.meta["n_inter"]
        assert np.array_equal(got[nint:].astype(np.int64), want)


def test_split_guard():
    from pql import split_guard
    for name in ["google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/r13/detection_events.b8",
                 "google_72Q_repetition_code_d29/Z/sample_11/detection_events.b8",
                 "google_72Q_repetition_code_d29/X/sample_95/metadata.json",
                 "/home/user/data/sealed/whatever.b8", "/home/user/data/tuning/stim/S2_p0.001/detection_events.b8"]:
        assert split_guard.is_sealed_name(name)
        if not split_guard.frozen():  # after prereg/FREEZE.md the guard opens the sealed members (SPLIT.md rule 2)
            with pytest.raises(PermissionError):
                split_guard.check(name)
    for name in ["google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/r13/detection_events.b8",
                 "google_105Q_surface_code_d3_d5_d7/d3_at_q6_7/X/r13/detection_events.b8",
                 "google_72Q_repetition_code_d29/Z/sample_64/detection_events.b8",
                 "/home/user/data/tuning/stim/S1_p0.001/detection_events.b8"]:
        assert not split_guard.is_sealed_name(name)


def test_split_guard_relative_paths(tmp_path, monkeypatch):
    from pql import split_guard
    d = tmp_path / "stim" / "S2_p0.001"
    d.mkdir(parents=True)
    monkeypatch.chdir(d)
    assert split_guard.is_sealed_name("detection_events.b8")
    monkeypatch.chdir(tmp_path)
    assert split_guard.is_sealed_name("stim/S2_p0.001/detection_events.b8")
    assert split_guard.is_sealed_name("S3_p0.001/detection_events.b8")
    assert not split_guard.is_sealed_name("stim/S1_p0.001/detection_events.b8")


# ---- M1 repair R2-AND: AND-moment executor with kept compacted parents + exact inclusion–exclusion (engine/pqland.cpp)
from pql import andexec  # noqa: E402


@pytest.mark.parametrize("k", [1, 63, 64, 65, 1000, 64 * 37 + 5])
@pytest.mark.parametrize("bw", [1, 3, 16])
@pytest.mark.parametrize("p", [0.05, 0.3])
def test_and_route_matches_reference(k, bw, p):
    n = 23
    x, raw, cols = make_data(k, n, p, k * 11 + bw)
    masks = make_masks(n, k + 1) + [()]  # include the empty mask (count 0)
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    pl = andexec.AndPlan(masks, n)
    for reuse in (1, 0):
        for th in (1, 3):
            got, st, mom = andexec.run(cols, k, pl, block_words=bw, threads=th, reuse=reuse, want_moments=True)
            assert np.array_equal(got, want), (reuse, th)
    # every target's AND count equals the direct count
    assert pl.info["targets"] == len(mom)


def test_and_route_moments_and_padding():
    k, n = 130, 7
    x, raw, cols = make_data(k, n, 0.5, 21)
    cols = cols.copy()
    cols[:, -1] |= np.uint64(~((1 << (k % 64)) - 1) & 0xFFFFFFFFFFFFFFFF)  # garbage in padding bits
    masks = [(0, 1, 2, 3), (1, 4), (5,), (2, 5, 6)]
    want, _ = ref.odd_counts_from_b8(np.packbits(x, axis=1, bitorder="little")[:, :1], n, masks)
    pl = andexec.AndPlan(masks, n)
    for reuse in (1, 0):
        got, _, mom = andexec.run(cols, k, pl, block_words=1, threads=2, reuse=reuse, want_moments=True)
        assert np.array_equal(got, want)
    # targets are weight-major, lexicographic within a weight: check each AND count directly
    tg = sorted({tuple(c) for y in masks for r in range(1, len(y) + 1) for c in itertools.combinations(y, r)},
                key=lambda y: (len(y), y))
    direct = [int(np.all(x[:, list(y)], axis=1).sum()) for y in tg]
    assert mom.tolist() == direct


def test_and_route_flipped_bit():
    k, n = 2000, 19
    x, raw, cols = make_data(k, n, 0.1, 5)
    masks = make_masks(n, 9)
    pl = andexec.AndPlan(masks, n)
    base, _, _ = andexec.run(cols, k, pl, block_words=4, threads=2)
    x2 = x.copy()
    x2[777, 4] ^= True
    cols2 = layout.bool_to_columns(x2)
    got, _, _ = andexec.run(cols2, k, pl, block_words=4, threads=2)
    changed = {masks[i] for i in np.nonzero(got != base)[0]}
    assert changed == {y for y in masks if 4 in y}


@pytest.mark.parametrize("k", [1, 65, 64 * 37 + 5])
def test_b2_fused_matches_reference(k):
    n = 23
    x, raw, cols = make_data(k, n, 0.3, k + 3)
    masks = make_masks(n, k + 2) + [()]
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    pl = andexec.AndPlan(masks, n)
    order = np.random.default_rng(1).permutation(len(masks)).astype(np.int32)
    for bw in (1, 5, 64):
        for th in (1, 3):
            got, _ = andexec.run_b2_fused(cols, k, pl, block_words=bw, threads=th, order=order)
            assert np.array_equal(got, want)
    gotand, _ = andexec.run_b2_fused(cols, k, pl, block_words=7, threads=2, op=1)
    assert gotand.tolist() == [int(np.all(x[:, list(y)], axis=1).sum()) if y else 0 for y in masks]


@pytest.mark.parametrize("k", [65, 3000])
@pytest.mark.parametrize("p", [0.05, 0.3])
def test_and_route_weighted_matches_reference(k, p):
    n = 13
    x, raw, cols = make_data(k, n, p, k + 17)
    masks = make_masks(n, 5, n_edges=25) + [()]
    rng = np.random.default_rng(3)
    R = 37
    wts = rng.multinomial(k, [1.0 / k] * k, size=R)
    _, want = ref.odd_counts_from_b8(raw, n, masks, weights=wts)
    want = np.asarray(want).reshape(len(masks), R) if np.asarray(want).ndim == 2 else np.asarray(want)
    wsm = andexec.shot_major_weights(wts)
    pl = andexec.AndPlan(masks, n)
    for reuse in (1, 0):
        for bw in (1, 4):
            got, _ = andexec.run_weighted(cols, k, pl, wsm, R, block_words=bw, threads=2, reuse=reuse)
            assert np.array_equal(got, want), (reuse, bw)
    got, _ = andexec.run_b2_fused_weighted(cols, k, pl, wsm, R, block_words=3, threads=2)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("beta", [0.0, 300.0, 1e9])
def test_and_route_budgeted_selection_exact(beta):
    k, n = 64 * 21 + 9, 17
    x, raw, cols = make_data(k, n, 0.2, 31)
    masks = make_masks(n, 7, n_edges=40)
    want, wwant = ref.odd_counts_from_b8(raw, n, masks,
                                         weights=np.random.default_rng(2).multinomial(k, [1.0 / k] * k, size=5))
    pl = andexec.AndPlan(masks, n)
    st = andexec.select(cols, k, pl, 4, beta, n_sample=3)
    assert st["kept"] >= 0
    for th in (1, 2):
        got, _, _ = andexec.run(cols, k, pl, block_words=4, threads=th, reuse=1)
        assert np.array_equal(got, want)
    wts = np.random.default_rng(2).multinomial(k, [1.0 / k] * k, size=5)
    got, _ = andexec.run_weighted(cols, k, pl, andexec.shot_major_weights(wts), 5, block_words=4, threads=2)
    assert np.array_equal(got, wwant)


def test_backends_w4_w2_match_b2():
    """Native generators: PQL backend (budgeted, gated or not) returns exactly B2's counts at every call."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 40 + 3, 14
    x, raw, cols = make_data(k, n, 0.12, 77)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    for gate in (0.0, 1e12):
        b2 = backends.B2Session(c, 2, 8)
        pq = backends.PQLSession(c, 2, 8, beta_bytes=2000, gate_ns=gate, plan_ratio=(0.0 if gate == 0.0 else 3.0))
        log_b, cache_b = gen.w4(n, k, b2.counter, b2.moments, cell="t")
        log_p, cache_p = gen.w4(n, k, pq.counter, pq.moments, cell="t")
        assert cache_b.c == cache_p.c
        rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
        rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]
    for pc in (0.0, 2.0, 1e9):  # projected route (all projected / cost model / all direct)
        b2 = backends.B2Session(c, 2, 8)
        pq = backends.PQLSession(c, 3, 8, beta_bytes=2000, route="proj", proj_cost=pc)
        log_b, cache_b = gen.w4(n, k, b2.counter, b2.moments, cell="t")
        log_p, cache_p = gen.w4(n, k, pq.counter, pq.moments, cell="t")
        assert cache_b.c == cache_p.c
        rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
        rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]


@pytest.mark.parametrize("th", [2, 5])
def test_parallel_planner_and_store_match_serial(th):
    """M1 repair attempt 2: the sort-based parallel planner gives the serial plan's targets and exact counts; the
    sorted known store answers fills / gets exactly as the scalar results it was given (last write wins)."""
    k, n = 64 * 9 + 17, 31
    x, raw, cols = make_data(k, n, 0.2, 314 + th)
    masks = make_masks(n, 3 + th, n_edges=120)
    masks = masks + masks[:40][::-1] + [()]  # duplicates, reversed order, the empty mask
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    p1 = andexec.AndPlan(masks, n, threads=1)
    pt = andexec.AndPlan(masks, n, threads=th)
    assert andexec.targets(p1) == andexec.targets(pt) and p1.info == pt.info
    for pl in (p1, pt):
        got, _, mom = andexec.run(cols, k, pl, block_words=2, threads=th, reuse=1, want_moments=True)
        assert np.array_equal(got, want)
    tg = andexec.targets(pt)
    direct = np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in tg], np.uint64)
    assert np.array_equal(mom, direct)
    st = andexec.KnownStore()
    half = andexec.AndPlan(masks[: len(masks) // 2], n, threads=th)
    _, _, mh = andexec.run(cols, k, half, block_words=2, threads=th, want_moments=True)
    st.update(half, mh)
    flags, km, nk = st.fill(pt)
    th_set = set(andexec.targets(half))
    assert nk == len(th_set) and all(bool(f) == (y in th_set) for f, y in zip(flags, tg))
    assert all(int(v) == int(d) for f, v, d in zip(flags, km, direct) if f)
    rows = [y for y in tg[:50]]
    arr = andexec.mask_array([tuple(reversed(y)) for y in rows])  # unsorted rows are keyed by their set
    v, found = st.get(arr)
    assert all(bool(f) == (y in th_set) for f, y in zip(found, rows))
    st.put(arr, np.arange(len(rows), dtype=np.uint64) + 7)
    v, found = st.get(arr)
    assert found.all() and v.tolist() == list(range(7, 7 + len(rows)))
    st.put(andexec.mask_array([rows[0], rows[0]]), np.array([1, 2], np.uint64))  # last write wins
    assert st.get(andexec.mask_array([rows[0]]))[0][0] == 2


@pytest.mark.parametrize("k", [65, 64 * 21 + 9])
def test_high_weight_masks_exact(k):
    """Engine weight <= 8 (W4p): AND route (kept parents / conversion only), B2 fused XOR and AND, all exact."""
    n = 20
    x, raw, cols = make_data(k, n, 0.35, 900 + k)
    rnd = random.Random(k)
    W = andexec.MAXW
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, W)))) for _ in range(70)} | {tuple(range(W))},
                   key=lambda y: (len(y), y))
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    pl = andexec.AndPlan(masks, n, threads=3)
    assert max(len(y) for y in masks) == W and pl.info[f"w{W}"] > 0
    for reuse in (1, 0):
        for th in (1, 4):
            if reuse:
                andexec.select(cols, k, pl, 2, 1e9)
            got, _, mom = andexec.run(cols, k, pl, block_words=2, threads=th, reuse=reuse, want_moments=True)
            assert np.array_equal(got, want), (reuse, th)
    tg = andexec.targets(pl)
    assert mom.tolist() == [int(np.all(x[:, list(y)], axis=1).sum()) for y in tg]
    plb = andexec.AndPlan(masks, n, closure=False)
    c, _ = andexec.run_b2_fused(cols, k, plb, 3, 2)
    assert np.array_equal(c, want)
    a, _ = andexec.run_b2_fused(cols, k, plb, 3, 2, op=1)
    assert a.tolist() == [int(np.all(x[:, list(y)], axis=1).sum()) for y in masks]
    with pytest.raises(ValueError):
        andexec.mask_array([tuple(range(andexec.MAXW + 1))])


def test_backends_w4p_match_reference():
    """W4p (pyGSTi request sequence, weights up to 8) through B2 and PQL sessions: same counts, same events as a
    plain numpy counter."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 80 + 1, 12
    rng = np.random.default_rng(4242)
    edges = [tuple(range(8)), (4, 5, 6, 7, 8, 9, 10), (1, 3, 9, 11), (2, 6), (0,), (11,)]
    x = np.zeros((k, n), bool)
    for e in edges:  # planted high-weight mechanisms make the lattice search go deep
        f = rng.random(k) < 0.06
        x[:, list(e)] ^= f[:, None]
    cols = layout.bool_to_columns(x)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")

    def npc(ms):
        return np.array([int(np.bitwise_xor.reduce(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    _, ev0, cache0 = gen.w4p(n, k, npc, max_weight=8, cell="t")
    assert max(len(y) for y in cache0.c) >= 7 and max(len(e) for e in ev0) >= 6
    keep = andexec.PROJ_MIN_PER_DET
    andexec.PROJ_MIN_PER_DET = 0  # tiny synthetic calls: let route pauto take the projected route
    for sess in (backends.B2Session(c, 2, 4), backends.PQLSession(c, 2, 4, beta_bytes=4000, gate_ns=0.0, plan_ratio=0.0),
                 backends.PQLSession(c, 3, 8, beta_bytes=0, reuse=0, gate_ns=0.0, plan_ratio=0.0),
                 backends.PQLSession(c, 2, 4, beta_bytes=4000, route="trie"),
                 backends.PQLSession(c, 3, 5, beta_bytes=4000, gate_ns=0.0, plan_ratio=0.0, route="auto"),
                 backends.PQLSession(c, 2, 4, beta_bytes=4000, route="proj"),
                 backends.PQLSession(c, 2, 64, beta_bytes=4000, route="proj", proj_cost=0.0),
                 backends.PQLSession(c, 2, 64, beta_bytes=4000, route="pauto", gate_ns=0.0, plan_ratio=0.0,
                                     proj_cost=0.0)):
        _, ev, cache = gen.w4p(n, k, sess.counter, max_weight=8, cell="t")
        assert ev == ev0 and cache.c == cache0.c
        rt = getattr(sess, "route", "and")
        if rt != "and":
            assert any(cl[0] == ("proj" if rt in ("proj", "pauto") else "trie") for cl in sess.calls)
    andexec.PROJ_MIN_PER_DET = keep


@pytest.mark.parametrize("hs", [0, 1])
@pytest.mark.parametrize("k", [1, 63, 64, 1000, 4097, 64 * 300 + 5])
def test_trie_xor_exact(k, hs):
    """Prefix-trie XOR route: subset-closed, prefix-sharing, unordered rows, duplicates, unrequested ancestors and
    weight-MAXW masks, every block size / thread count — equal to the reference and to B2."""
    n = 24
    x, raw, cols = make_data(k, n, 0.4, 1300 + k)
    rnd = random.Random(7 * k)
    W = andexec.MAXW
    base = [tuple(sorted(rnd.sample(range(n), rnd.randint(1, W)))) for _ in range(40)]
    closed = sorted({s for y in base[:6] for r in range(1, len(y) + 1) for s in itertools.combinations(y, r)})
    masks = base + closed + base[:5] + [tuple(range(n - W, n))]
    rows = [tuple(rnd.sample(y, len(y))) for y in masks]  # any order inside a row
    want, _ = ref.odd_counts_from_b8(raw, n, [tuple(sorted(y)) for y in masks])
    arr = andexec.mask_array(rows)
    andexec.set_popcount(hs)
    for bw in (1, 2, 5, 64, 100, 256):
        for th in (1, 3):
            got, st = andexec.run_trie(cols, k, arr, block_words=bw, threads=th)
            assert np.array_equal(got, want), (bw, th)
    assert st["distinct"] == len(set(tuple(sorted(y)) for y in masks)) and st["xors"] < st["reads"]
    tp = andexec.TriePlan(arr, n, threads=2)
    assert (tp.xors, tp.reads, tp.distinct, tp.loads) == (st["xors"], st["reads"], st["distinct"], st["loads"])
    assert tp.xors <= tp.loads <= tp.reads
    for bw in (3, 64, 256):
        got, _ = tp.run(cols, k, bw, 2)
        assert np.array_equal(got, want), bw
    plb = andexec.AndPlan([tuple(sorted(y)) for y in masks], n, closure=False)
    for bw in (3, 64, 256):
        c, _ = andexec.run_b2_fused(cols, k, plb, bw, 2)
        assert np.array_equal(c, want), bw
        a, _ = andexec.run_b2_fused(cols, k, plb, bw, 2, op=1)
        assert a.tolist() == [int(np.all(x[:, list(sorted(y))], axis=1).sum()) for y in masks], bw
    andexec.set_popcount(0)


@pytest.mark.parametrize("hs", [0, 1])
@pytest.mark.parametrize("k", [1, 63, 64, 1000, 4097, 64 * 300 + 5])
def test_trie_grouped_exact(k, hs):
    """Repair attempt 20 d: the group-parallel walk and the grouped no-sharing evaluator equal the reference for
    every block size, thread count and group budget (one group per root up to one group for everything), with
    duplicates, unordered rows, unrequested ancestors and weight-MAXW masks."""
    n = 40
    x, raw, cols = make_data(k, n, 0.4, 2300 + k)
    rnd = random.Random(11 * k)
    W = andexec.MAXW
    base = [tuple(sorted(rnd.sample(range(n), rnd.randint(1, W)))) for _ in range(80)]
    closed = sorted({s for y in base[:6] for r in range(1, len(y) + 1) for s in itertools.combinations(y, r)})
    masks = base + closed + base[:5] + [tuple(range(n - W, n))] + [(3,), (3,), (5, 9)]
    rows = [tuple(rnd.sample(y, len(y))) for y in masks]
    want, _ = ref.odd_counts_from_b8(raw, n, [tuple(sorted(y)) for y in masks])
    arr = andexec.mask_array(rows)
    andexec.set_popcount(hs)
    tp = andexec.TriePlan(arr, n, threads=2)
    for share in (1, 0):
        for gb in (1.0, 4096.0, 1e12):
            for bw in (1, 5, 64, 256):
                for th in (1, 3):
                    got, secs, info = tp.run_grouped(cols, k, bw, th, gbytes=gb, share=share)
                    assert np.array_equal(got, want), (share, gb, bw, th)
                    assert info["groups"] >= 1 and 0.0 < info["gmax_share"] <= 1.0
    _, _, one = tp.run_grouped(cols, k, 64, 2, gbytes=1e12)
    _, _, many = tp.run_grouped(cols, k, 64, 2, gbytes=1.0)
    assert many["groups"] >= one["groups"] and many["over_share"] == 1.0
    andexec.set_popcount(0)


def test_request_orders_and_b2_sessions():
    """M1-A8: every request order is a permutation; walk = sorted by the reversed detector sequence; B2 sessions in
    every order give the same counts."""
    from pql import backends
    from pql.plan import greedy  # noqa: F401

    class Cell:
        pass
    k, n = 64 * 9 + 3, 14
    x, raw, cols = make_data(k, n, 0.3, 77)
    rnd = random.Random(5)
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 4)))) for _ in range(120)},
                   key=lambda y: (len(y), y))
    support = sorted({y for y in masks if len(y) >= 3})
    for o in andexec.B2_ORDERS:
        od = andexec.request_order(masks, o, support)
        if o == "lex":
            assert od is None
            continue
        assert sorted(od.tolist()) == list(range(len(masks))), o
    walk = andexec.request_order(masks, "walk")
    assert [masks[i] for i in walk] == sorted(masks, key=lambda y: tuple(sorted(y, reverse=True)))
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, raw
    for o in ("lex", "loc", "walk"):
        assert np.array_equal(backends.B2Session(c, 2, 3, order=o).counter(masks), want), o
    for blk in (0, 64, 256, 1024):  # repair 20 (F7): the grouped no-sharing configuration of B2
        assert np.array_equal(backends.B2Session(c, 2, blk, order="grp").counter(masks), want), blk
        mom = backends.B2Session(c, 2, blk, order="grp").moments(masks)
        assert list(mom) == [int(np.all(x[:, list(y)], axis=1).sum()) for y in masks], blk


@pytest.mark.parametrize("r21", [False, True])
@pytest.mark.parametrize("r20", [False, True])
def test_r20_routes_exact(r20, r21):
    """Repair 20 (v17): PQL's trie route (group-parallel walk) and the large wide-column parity fallback (grouped
    no-sharing pass) give exact counts; W > DIRECT_MP_WORDS so that the fallback branch is reached."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * (andexec.DIRECT_MP_WORDS + 5) + 7, 30
    x, raw, cols = make_data(k, n, 0.2, 99)
    rnd = random.Random(21)
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 5)))) for _ in range(400)},
                   key=lambda y: (len(y), y))
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    c = Cell(); c.k, c.n, c.cols, c.raw, c.name, c.support = k, n, cols, raw, "t", []
    for route in ("trie", "v4"):
        for blk in (64, 256, 1024):
            s = backends.PQLSession(c, 3, blk, 8 << 20, route=route, r20=r20, r21=r21, small_ns=0.0)
            s.gate_ns = 0.0
            assert np.array_equal(np.asarray(s.counter(masks), np.int64), want), (route, blk)


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_call_stats_matches_numpy(threads):
    """Repair 22 (v19): the native call statistics equal the numpy screens' numbers (reads, weight-2 rows, distinct
    detectors), on small (serial) and large (parallel) arrays, with trailing and interior padding, unsorted rows,
    duplicate ids within and across rows, empty arrays, n = 0, and non-contiguous int32 views."""
    rnd = np.random.default_rng(22 + threads)

    def check(arr, n):
        reads, w2, d = andexec.call_stats(arr, n, threads)
        assert reads == int((arr >= 0).sum())
        assert w2 == int(((arr >= 0).sum(1) == 2).sum())
        assert d == len(np.unique(arr[arr >= 0]))

    for M, maxw, n in ((1, 1, 1), (7, 3, 5), (500, 8, 40), (5000, 8, 3000), (20000, 4, 70)):
        w = rnd.integers(0, maxw + 1, M)
        arr = np.full((M, maxw), -1, np.int32)
        for i in range(M):
            kk = int(min(w[i], n))
            arr[i, :kk] = np.sort(rnd.choice(n, size=kk, replace=False))
        check(arr, n)
        sh = arr.copy()
        for i in range(M):
            rnd.shuffle(sh[i])  # interior padding, unsorted rows
        check(sh, n)
        dup = rnd.integers(-1, n, (M, maxw)).astype(np.int32)  # duplicates within rows
        check(dup, n)
        big = np.full((M, 2 * maxw), -1, np.int32)
        big[:, ::2] = arr
        check(big[:, ::2], n)  # non-contiguous view
        check(arr[: M // 2], n)  # leading slice
    check(np.zeros((0, 8), np.int32), 5)
    check(np.full((3, 4), -1, np.int32), 0)
    check(np.zeros((4, 0), np.int32), 3)
    with pytest.raises(ValueError):
        andexec.call_stats(np.array([[0, 5]], np.int32), 5, threads)
    with pytest.raises(TypeError):
        andexec.call_stats(np.array([[0.5]]), 1, threads)


def _r22_fixture(shape):
    rnd = random.Random(2200 + len(shape))
    if shape == "many":  # >= GROUP_TRIE_MIN_M requests (group trie with sharing reachable)
        k, n = 64 * 1200 + 3, 400  # W = 1201 words: the trie screen passes (CR x reads x W >= 3 x 100 ns x M)
        masks = set()
        while len(masks) < 110000:  # subset closures: shared prefixes, so the trie's load screen passes
            y = tuple(sorted(rnd.sample(range(n), 7)))
            masks.update(t for r in range(1, 8) for t in itertools.combinations(y, r))
        return k, n, sorted(masks, key=lambda y: (len(y), y))
    k = 64 * (andexec.DIRECT_MP_WORDS + 5) + 7
    if shape == "subsets":
        n = 40
        sup = [tuple(sorted(rnd.sample(range(n), rnd.randint(2, 6)))) for _ in range(60)]
        masks = {s for y in sup for r in range(1, len(y) + 1) for s in itertools.combinations(y, r)}
    elif shape == "pairs":  # > 1000 weight-2 rows and >= half the call: the pair test runs
        n = 90
        masks = {tuple(sorted(rnd.sample(range(n), 2))) for _ in range(2600)} | {(i,) for i in range(n)} |                 {tuple(sorted(rnd.sample(range(n), 3))) for _ in range(300)}
    else:
        n = 40
        masks = {tuple(sorted(rnd.sample(range(n), rnd.randint(3, 8)))) for _ in range(3000)}
    return k, n, sorted(masks, key=lambda y: (len(y), y))


@pytest.mark.parametrize("shape", ["subsets", "pairs", "deep", "many"])
def test_r22_decisions_identical(shape):
    """Repair 22 (v19 = v18 with cheaper screens): identical answers, physical-path records and call labels as v18 on
    the route branches the request shapes reach (W1-like subset closures, pair-heavy calls with the pair test, deep
    calls, >= 100 k requests), at every block, with and without the small-call gate; asserts which branches ran."""
    from pql import backends

    class Cell:
        pass
    k, n, masks = _r22_fixture(shape)
    x, raw, cols = make_data(k, n, 0.2, 77)
    c = Cell(); c.k, c.n, c.cols, c.raw, c.name, c.support = k, n, cols, raw, "t", []
    seen = set()
    blocks = (256,) if shape == "many" else (64, 256, 1024)
    for blk in blocks:
        for gate in (None, 0.0):
            out = []
            for r22 in (False, True):
                s = backends.PQLSession(c, 3, blk, 8 << 20, route="v4", r22=r22, r23=False)
                if gate is not None:
                    s.gate_ns, s.small_ns, s.plan_ns_per_mask = gate, gate, gate
                a = np.asarray(s.counter(masks), np.int64)
                m = np.asarray(s.moments(masks[: len(masks) // 2]), np.int64)
                out.append((a.tolist(), m.tolist(), list(s.phys), [cl[0] for cl in s.calls if cl[0] != "ret_skip"],
                            s.gated))
            assert out[0] == out[1], (shape, blk, gate)
            seen |= {p[0] for p in out[1][2]}
    print(shape, sorted(seen))
    want = {"subsets": {"gdirect_t", "fallback", "small"}, "pairs": {"gdirect", "small"},
            "deep": {"gdirect", "small"}, "many": {"gtrie", "fallback", "small"}}[shape]  # trie screen true / false
    assert want <= seen, (shape, seen)


def _r23_cell(shape):
    from pql import backends  # noqa: F401

    class Cell:
        pass
    k, n, masks = _r22_fixture(shape)
    x, raw, cols = make_data(k, n, 0.2, 77)
    c = Cell(); c.k, c.n, c.cols, c.raw, c.name, c.support = k, n, cols, raw, "t", []
    return c, masks


@pytest.mark.parametrize("shape", ["subsets", "pairs", "deep"])
def test_r23_matched_layout_and_bounded_gdirect(shape):
    """Repair 23 (v20, prereg/M2.md F11): answers identical to v19 at every block, with and without the small-call
    gate; (a) at block 1024 (ceil(W / 1024) >= threads) every native no-sharing pass runs block-parallel at 1024, at
    blocks 64 / 256 the native layouts equal v19's; (b) the grouped no-sharing fallback only inside its shape region
    (mean weight in [1.744, 3.018], M <= GDIRECT_MAX_M), elsewhere the native fallback."""
    from pql import backends
    c, masks = _r23_cell(shape)
    W = c.cols.shape[1]
    assert W > andexec.DIRECT_MP_WORDS and -(-W // 1024) >= 3
    seen = set()
    for blk in (64, 256, 1024):
        for gate in (None, 0.0):
            out = []
            for r23 in (False, True):
                s = backends.PQLSession(c, 3, blk, 8 << 20, route="v4", r23=r23)
                if gate is not None:
                    s.gate_ns, s.small_ns, s.plan_ns_per_mask = gate, gate, gate
                a = np.asarray(s.counter(masks), np.int64)
                m = np.asarray(s.moments(masks[: len(masks) // 2]), np.int64)
                out.append((a.tolist(), m.tolist(), list(s.phys)))
            assert out[0][:2] == out[1][:2], (shape, blk, gate)
            p19, p20 = out[0][2], out[1][2]
            seen |= {(blk, p[0], p[1]) for p in p20}
            nat = ("small", "fallback")
            if blk < 1024:  # (a) leaves sessions below block 1024 alone
                assert len(p19) == len(p20)
                assert all(a == b for a, b in zip(p19, p20) if a[0] in nat and b[0] in nat), (shape, blk, gate)
            else:  # (a) every native no-sharing pass block-parallel at 1024
                assert all(p[1] == 1024 for p in p20 if p[0] in nat), (shape, gate, p20)
            mw = None
            if shape == "deep":  # mean weight ~5.5 > 3.018: (b) native fallback where v19 ran the grouped pass
                assert "gdirect" not in {p[0] for p in p20}
                if gate == 0.0:
                    assert "gdirect" in {p[0] for p in p19} and "fallback" in {p[0] for p in p20}, (p19, p20)
            if shape == "pairs" and gate == 0.0:  # M below GDIRECT_MIN_M (note 1): the native fallback
                assert "gdirect" in {p[0] for p in p19} and "gdirect" not in {p[0] for p in p20}, (p19, p20)
    print(shape, sorted(seen, key=str))
    assert any(b == 1024 and r in ("small", "fallback") and blk_ == 1024 for b, r, blk_ in seen), seen


def test_r23_gdirect_call_size_bound(monkeypatch):
    """F11 (b): a call above GDIRECT_MAX_M requests leaves the grouped fallback for the native pass (bound lowered)."""
    from pql import backends
    c, masks = _r23_cell("pairs")
    res = {}
    monkeypatch.setattr(backends, "GDIRECT_MIN_M", 1)  # the fixture's calls are below the registered lower bound
    for mx in (backends.GDIRECT_MAX_M, 100):
        monkeypatch.setattr(backends, "GDIRECT_MAX_M", mx)
        s = backends.PQLSession(c, 3, 256, 8 << 20, route="v4")
        s.gate_ns, s.small_ns, s.plan_ns_per_mask = 0.0, 0.0, 0.0
        res[mx] = (np.asarray(s.counter(masks), np.int64).tolist(), {p[0] for p in s.phys}, list(s.pair_rejects))
    assert res[100][0] == res[max(res)][0]
    assert "gdirect" in res[max(res)][1] and "gdirect" not in res[100][1], res
    rj = res[100][2]  # F11 (c): (call index, rows, reason, predicted horizontal ns, predicted native ns, detectors)
    assert rj and rj[0][1] > 1000 and rj[0][2] in ("indep", "emp") and rj[0][3] is not None and rj[0][4] > 0


def test_r23_gdirect_lower_bound(monkeypatch):
    """F11 note 1: a call below GDIRECT_MIN_M requests takes the native fallback; at the bound, the grouped pass."""
    from pql import backends
    c, masks = _r23_cell("pairs")
    got = {}
    for mn in (len(masks) + 1, len(masks)):
        monkeypatch.setattr(backends, "GDIRECT_MIN_M", mn)
        s = backends.PQLSession(c, 3, 256, 8 << 20, route="v4")
        s.gate_ns, s.small_ns, s.plan_ns_per_mask = 0.0, 0.0, 0.0
        got[mn] = (np.asarray(s.counter(masks), np.int64).tolist(), {p[0] for p in s.phys})
    assert got[len(masks)][0] == got[len(masks) + 1][0]
    assert "gdirect" not in got[len(masks) + 1][1] and "gdirect" in got[len(masks)][1], got


@pytest.mark.parametrize("case", ["narrow_w", "few_blocks"])
def test_r23_layout_guards(case):
    """F11 (a) guards: no block-parallel override when W <= DIRECT_MP_WORDS, or when ceil(W / 1024) < threads."""
    from pql import backends

    class Cell:
        pass
    rnd = random.Random(9)
    n = 200
    k = 64 * andexec.DIRECT_MP_WORDS - 5 if case == "narrow_w" else 64 * (andexec.DIRECT_MP_WORDS + 100) + 1
    th = 3 if case == "narrow_w" else 8  # few_blocks: ceil(W / 1024) = 5 < 8 threads
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 3)))) for _ in range(500)}, key=lambda y: (len(y), y))
    x, raw, cols = make_data(k, n, 0.2, 31)
    c = Cell(); c.k, c.n, c.cols, c.raw, c.name, c.support = k, n, cols, raw, "t", []
    out = []
    for r23 in (False, True):
        s = backends.PQLSession(c, th, 1024, 8 << 20, route="v4", r23=r23)
        out.append((np.asarray(s.counter(masks), np.int64).tolist(), list(s.phys), s._a1(cols.shape[1])))
    assert out[0][:2] == out[1][:2] and out[1][2] is False, out[1][1:]


def test_r23_cocount_sequence_b1024():
    """F11 (a) with co-counting: a parity / moment / parity / moment sequence at block 1024 (block-parallel small
    calls skip the co-counted AND pass) gives the same answers as v19 and as from-scratch AND counts."""
    from pql import backends

    class Cell:
        pass
    rnd = random.Random(12)
    n = 200
    k = 64 * (andexec.DIRECT_MP_WORDS + 5) + 7
    x, raw, cols = make_data(k, n, 0.2, 41)
    c = Cell(); c.k, c.n, c.cols, c.raw, c.name, c.support = k, n, cols, raw, "t", []
    lv = [sorted({tuple(sorted(rnd.sample(range(n), w))) for _ in range(300)}) for w in (2, 3)]
    res = []
    for r23 in (False, True):
        s = backends.PQLSession(c, 3, 1024, 8 << 20, route="v4", r23=r23, momret=True, cocount=True)
        seq, co_on = [], []
        for ms in lv:
            seq.append(np.asarray(s.counter(ms), np.int64).tolist())
            seq.append(np.asarray(s.moments(ms), np.int64).tolist())
            co_on.append(s._co_on)
        res.append((seq, list(s.phys), co_on, [cl[0] for cl in s.calls]))
    assert res[0][0] == res[1][0]
    for j, ms in enumerate(lv):  # from-scratch AND counts of every moment call
        assert res[1][0][2 * j + 1] == [int(np.logical_and.reduce(x[:, list(y)], axis=1).sum()) for y in ms]
    assert res[0][2][0] and res[1][2][0], res  # co-counting enabled after the first parity / moment pair
    assert "gated_co" in res[0][3] and "gated_co" in res[1][3], (res[0][3], res[1][3])
    assert ("small", 1024) in res[1][1][2:] and ("small", None) in res[0][1][2:], (res[0][1], res[1][1])


@pytest.mark.parametrize("co", [False, True])
def test_small_block_parallel_request(co):
    """F11 (a) engine: mp_words < 0 makes pql_small / pql_small_co run block-parallel (st[3] = 0), exact counts."""
    import ctypes as C
    k, n = 64 * 5000 + 9, 200  # rho = sum(w) / distinct ~ 5 <= 16
    x, raw, cols = make_data(k, n, 0.2, 2301)
    rnd = random.Random(5)
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 4)))) for _ in range(400)}, key=lambda y: (len(y), y))
    arr = andexec.mask_array(masks)
    want = np.array([int(np.logical_xor.reduce(x[:, list(y)], axis=1).sum()) for y in masks], np.int64)
    W = cols.shape[1]
    L = andexec.lib()
    for mpw in (andexec.DIRECT_MP_WORDS, -1):
        out = np.empty(len(masks), np.int64)
        st = np.zeros(4, np.float64)
        if co:
            cob = np.empty(len(masks), np.int64)
            rc = L.pql_small_co(arr.ctypes.data, len(masks), arr.shape[1], cols.ctypes.data, W, k, 1024, 3, 0.0, 1e18,
                                1 << 40, mpw, cob.ctypes.data, out.ctypes.data, st.ctypes.data)
        else:
            rc = L.pql_small(arr.ctypes.data, len(masks), arr.shape[1], cols.ctypes.data, W, k, 1024, 3, 0, 0.0, 1e18,
                             1 << 40, mpw, out.ctypes.data, st.ctypes.data)
        assert rc == 0
        assert np.array_equal(out, want)
        if mpw < 0:
            assert st[3] == 0.0
        else:
            assert st[3] == 1.0  # rho of this call <= 16: mask-parallel by the frozen rule


@pytest.mark.parametrize("k", [1, 64, 1000, 64 * 37 + 5])
def test_projected_route_exact(k):
    """Projected (conditional) execution: parity and AND counts equal the reference for every projection decision
    (all projected / all direct / cost model), with and without a parity store, auxiliaries, duplicates, weight-1 and
    empty masks, block sizes and threads; the store receives exact counts of the auxiliaries too."""
    n = 22
    x, raw, cols = make_data(k, n, 0.15, 2100 + k)
    rnd = random.Random(k + 3)
    W = andexec.MAXW
    masks = [tuple(sorted(rnd.sample(range(n), rnd.randint(1, W)))) for _ in range(150)]
    closed = sorted({s for y in masks[:5] for r in range(1, len(y) + 1) for s in itertools.combinations(y, r)})
    masks = masks + closed + masks[:7] + [()]
    rows = [tuple(rnd.sample(y, len(y))) for y in masks]
    arr = andexec.mask_array(rows)
    want, _ = ref.odd_counts_from_b8(raw, n, [tuple(sorted(y)) for y in masks])
    want_and = np.array([int(np.all(x[:, list(y)], axis=1).sum()) if y else 0 for y in masks], np.int64)
    rate = andexec.column_rates(cols, k)
    for hs in (0, 1):
        andexec.set_popcount(hs)
        for pc in (0.0, 2.0, 1e9):
            for op, w in ((0, want), (1, want_and)):
                pp = andexec.ProjPlan(arr, n, rate, op=op, proj_cost=pc, threads=2)
                for bw in (1, 3, 64, 256):
                    for th in (1, 3):
                        got, _ = pp.run(cols, k, bw, th)
                        assert np.array_equal(got, w), (hs, pc, op, bw, th)
    andexec.set_popcount(0)
    # parity store: first call fills it (incl. auxiliaries), a second call conditions on stored rests
    ps = andexec.KnownStore()
    half = len(masks) // 2
    pa = andexec.ProjPlan(arr[:half], n, rate, op=0, threads=2)
    got, _ = pa.run(cols, k, 64, 2, store=ps)
    assert np.array_equal(got, want[:half])
    assert len(ps) >= len({tuple(sorted(y)) for y in masks[:half] if y})
    pb = andexec.ProjPlan(arr[half:], n, rate, op=0, pstore=ps, threads=2)
    got, _ = pb.run(cols, k, 64, 2, store=ps)
    assert np.array_equal(got, want[half:])
    v, found = ps.get(arr)
    for i, y in enumerate(masks):
        if y and found[i]:
            assert v[i] == want[i]


def test_vectorized_orders_and_sampled_fallback():
    """M1-A10: order_from_arr equals request_order (walk, loc); a v3 session whose calls are all gated (sampled order)
    returns B2's counts."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 2100 + 7, 18
    x, raw, cols = make_data(k, n, 0.1, 99)
    rnd = random.Random(9)
    masks = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 4)))) for _ in range(300)},
                   key=lambda y: (len(y), y))
    arr = andexec.mask_array(masks)
    for o in ("walk", "loc"):
        assert andexec.order_from_arr(arr, o).tolist() == andexec.request_order(masks, o).tolist(), o
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, raw
    s = backends.PQLSession(c, 2, 16, beta_bytes=1e6, gate_ns=1e15, route="pauto", cr=1e3)  # big b2_pred: sample
    assert np.array_equal(s.counter(masks), want) and s.gated == 1


def test_pql_session_charges_all_work():
    """a moment call answered entirely from the store still costs time; a session's total
    covers the wall time of its calls (minus the mask conversion)."""
    import time as _t
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 50 + 1, 12
    x, raw, cols = make_data(k, n, 0.2, 5)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, raw
    masks = [(0, 1), (2, 3, 4), (1, 5, 7)]
    s = backends.PQLSession(c, 1, 8, beta_bytes=1e5, gate_ns=0.0, plan_ratio=0.0)
    s.moments(masks)
    t1 = s.total_secs
    s.moments(masks)  # all from the store
    assert s.total_secs > t1
    for route in ("and", "pauto", "trie"):
        s = backends.PQLSession(c, 1, 8, beta_bytes=1e5, route=route)
        t0 = _t.perf_counter()
        s.counter(masks)
        wall = _t.perf_counter() - t0
        assert s.total_secs <= wall + 1e-9 and s.total_secs >= 0.5 * wall


@pytest.mark.parametrize("k", [1, 63, 64, 511, 512, 64 * 33 + 5])
def test_pair_and_horizontal_exact(k):
    """Horizontal pair counting equals the AND counts of every requested pair (any order inside a pair, repeated
    pairs), every thread count; too many detectors -> None."""
    n = 40
    x, raw, cols = make_data(k, n, 0.3, 4400 + k)
    rnd = random.Random(k)
    pairs = [tuple(rnd.sample(range(n), 2)) for _ in range(300)] + [(3, 7), (7, 3)]
    want = np.array([int((x[:, a] & x[:, b]).sum()) for a, b in pairs], np.uint64)
    for th in (1, 3):
        for tile in (None, 7, 16, 64):
            got, _ = andexec.pair_and(cols, k, np.array(pairs), th, tile=tile)
            assert np.array_equal(got, want), (th, tile)
    assert andexec.pair_and(cols, k, np.array(pairs), 1, max_nd=5)[0] is None


def test_route_v4_pairs_and_vectorized_worth():
    """Repair attempt 4: route v4 (horizontal pairs + v3) equals B2 on native W2 / W4 / W4p sequences; the vectorized
    pre-closure test equals the list version."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 40 + 3, 14
    x, raw, cols = make_data(k, n, 0.12, 77)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    masks = make_masks(n, 4, n_edges=60)
    assert andexec.single_level_worth(cols, masks) == andexec.single_level_worth_arr(cols, andexec.mask_array(masks))
    keep = andexec.PAIR_INC_NS
    for inc in (keep, 0.0):  # model default, and forced horizontal
        andexec.PAIR_INC_NS = inc
        b2 = backends.B2Session(c, 2, 8)
        pq = backends.PQLSession(c, 3, 8, beta_bytes=2000, route="v4", gate_ns=0.0, plan_ratio=0.0, small_ns=0.0)
        _, cache_b = gen.w4(n, k, b2.counter, b2.moments, cell="t")
        _, cache_p = gen.w4(n, k, pq.counter, pq.moments, cell="t")
        assert cache_b.c == cache_p.c
        rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
        rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)] * 12  # >= 1000 pairs, duplicates
        allm = pairs + [(1,), (2, 5, 9)]
        want, _ = ref.odd_counts_from_b8(raw, n, allm)
        s = backends.PQLSession(c, 2, 8, beta_bytes=2000, route="v4", gate_ns=0.0, plan_ratio=0.0, small_ns=0.0)
        got = s.counter(allm)
        assert np.array_equal(got, want)
        if inc == 0.0:
            assert any(cl[0] == "pairs" for cl in s.calls)
    andexec.PAIR_INC_NS = keep


def test_moments_from_parity_native():
    """Repair attempt 8 (c): AND moments of singles / pairs derived natively from the preceding parity call equal the
    direct AND counts; a different mask array or a weight-3 request falls back to counting."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.15, 91)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    ms = [(a,) for a in range(0, n, 3)] + [(a, b) for a in range(n) for b in range(a + 1, n) if (a + b) % 4 == 0]
    want = np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    for th in (1, 3):
        s = backends.PQLSession(c, th, 8, 2000, route="v4")
        s.counter(ms)
        got = s.moments(ms)
        assert np.array_equal(got, want), th
        assert any(cl[0] in ("mom_from_parity", "mom_from_par") for cl in s.calls)  # r14 answers it first
        ms3 = ms + [(1, 2, 3)]
        s.counter(ms3)
        want3 = np.append(want, int(np.all(x[:, [1, 2, 3]], axis=1).sum()))
        assert np.array_equal(s.moments(ms3), want3)
        s.counter(ms[::-1])
        assert np.array_equal(s.moments(ms), want)


def test_deferred_retention_and_single_pops():
    """Repair attempts 11 / 12: parity answers are retained (deferred) only where moments from parities can pay off;
    singles' column counts come from the preceding parity call (no separate pass); results stay exact."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.15, 95)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    singles = [(a,) for a in range(n)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (a * b) % 5 == 1]
    for th in (1, 3):
        s = backends.PQLSession(c, th, 8, 2000, route="v4")  # W = 21 words: no retention possible
        s.counter(singles)
        assert not s._ppend and s._pstore is None
        assert np.array_equal(s.moments(singles), andc(singles))
        assert s._pop is not None and (s._pop >= 0).all()  # filled from the parity call
        mix = singles[::2] + pairs
        s.counter(mix)
        assert np.array_equal(s.moments(mix), andc(mix))
    keep, keepf = backends.MFP_LOOKUP_NS, backends.FLUSH_NS_PER_ROW
    backends.MFP_LOOKUP_NS = 0.0  # retention possible: deferred until the first eligible moment call
    backends.FLUSH_NS_PER_ROW = 0.0  # repair 19 (c) prices the deferred indexing; free here, as the lookups
    try:
        s = backends.PQLSession(c, 3, 8, 2000, route="v4")
        tri = [(a, a + 1, a + 3) for a in range(0, n - 3, 2)]
        tp = sorted({(y[i], y[j]) for y in tri for i in range(3) for j in range(i + 1, 3)})
        s.counter(singles)
        s.counter(tp)
        assert len(s._ppend) == 2 and s._pstore is None
        s.counter(tri)
        assert np.array_equal(s.moments(tri), andc(tri))
        assert not s._ppend and len(s._pstore) > 0
        assert any(cl[0] == "mom_from_parities" for cl in s.calls)
    finally:
        backends.MFP_LOOKUP_NS, backends.FLUSH_NS_PER_ROW = keep, keepf


def test_moments_from_subset_parities():
    """Repair attempt 9: AND moments of weight 1-5 from the parities of all subsets (Walsh-Hadamard identity) equal the
    direct AND counts; masks with an unknown subset parity are computed (partial path); W4 / W2 sequences agree with
    B2."""
    from pql import backends
    from pql.requests import gen
    import itertools

    class Cell:
        pass
    k, n = 64 * 25 + 11, 16
    x, raw, cols = make_data(k, n, 0.2, 93)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    rnd = random.Random(5)
    top = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(2, 5)))) for _ in range(40)})
    subs = sorted({s for y in top for r in range(1, len(y) + 1) for s in itertools.combinations(y, r)},
                  key=lambda y: (len(y), y))
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    keep, keepf = backends.MFP_LOOKUP_NS, backends.FLUSH_NS_PER_ROW
    backends.MFP_LOOKUP_NS = 0.0  # the cost gate would count these tiny-W moments directly
    backends.FLUSH_NS_PER_ROW = 0.0  # (repair 19 (c) prices the deferred indexing; free here, as the lookups)
    for th in (1, 3):
        s = backends.PQLSession(c, th, 8, 2000, route="v4")
        for w in range(1, 6):  # level-wise parities first
            lvl = [y for y in subs if len(y) == w]
            if lvl:
                s.counter(lvl)
        assert np.array_equal(s.moments(top), andc(top))
        assert any(cl[0] == "mom_from_parities" for cl in s.calls)
        extra = top + [(0, 1, 2, 3, 4, 5)]  # its 6-subset parity is unknown -> partial path
        assert np.array_equal(s.moments(extra), andc(extra))
    backends.MFP_LOOKUP_NS, backends.FLUSH_NS_PER_ROW = keep, keepf
    b2 = backends.B2Session(c, 2, 8)
    pq = backends.PQLSession(c, 3, 8, 2000, route="v4")
    _, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
    _, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
    assert cb.c == cp.c
    rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
    rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
    assert rb[2].c == rp[2].c and rb[1] == rp[1]


def test_and_dfs_executor_exact():
    """Repair attempt 10 (D2a): the block-local prefix-DFS AND executor (reuse = 2) equals the dense one (reuse = 0) —
    parity outputs and every target's AND count — for several blocks / threads, with and without known targets, on
    sparse data where empty-subtree pruning fires."""
    for p, seed in ((0.03, 101), (0.25, 102)):
        k, n = 64 * 37 + 13, 40
        x, raw, cols = make_data(k, n, p, seed)
        masks = make_masks(n, seed, n_edges=80)
        masks = sorted(set(masks) | {tuple(sorted(random.Random(seed).sample(range(n), 7)))}, key=lambda y: (len(y), y))
        want = np.array([int((np.bitwise_xor.reduce(x[:, list(y)], axis=1)).sum()) for y in masks], np.int64)
        for th, bw in ((1, 3), (3, 8), (2, 64)):
            pl = andexec.AndPlan(masks, n, threads=th)
            c0, _, m0 = andexec.run(cols, k, pl, bw, th, reuse=0, want_moments=True)
            c2, _, m2 = andexec.run(cols, k, pl, bw, th, reuse=2, want_moments=True)
            assert np.array_equal(c0, want) and np.array_equal(c2, want), (p, th, bw)
            assert np.array_equal(m0, m2), (p, th, bw)
            T = pl.info["targets"]
            known = (np.arange(T) % 3 == 0).astype(np.uint8)
            km = m0.copy()
            c3, _, m3 = andexec.run(cols, k, pl, bw, th, reuse=2, want_moments=True, known=known, known_m=km)
            assert np.array_equal(c3, want) and np.array_equal(m3, m0), (p, th, bw)


def test_native_loc_order():
    """The native first-detector-major order equals the vectorized one (weights <= 8, unordered input rows)."""
    rnd = random.Random(3)
    masks = sorted({tuple(sorted(rnd.sample(range(500), rnd.randint(1, 6)))) for _ in range(3000)},
                   key=lambda y: (len(y), y))
    arr = andexec.mask_array(masks)
    for th in (1, 4):
        assert andexec.loc_order_native(arr, th).tolist() == andexec.order_from_arr(arr, "loc").tolist()


@pytest.mark.parametrize("k", [1, 64, 1000, 64 * 70 + 3])
def test_direct_and_mask_parallel_exact(k):
    """Repair attempt 5: the native one-call pass (both orders, both parallel modes, parity and AND) and B2's
    mask-parallel variant equal the reference."""
    n = 20
    x, raw, cols = make_data(k, n, 0.3, 5100 + k)
    rnd = random.Random(k)
    masks = [tuple(sorted(rnd.sample(range(n), rnd.randint(1, 5)))) for _ in range(200)] + [()]
    arr = andexec.mask_array(masks)
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    want_and = np.array([int(np.all(x[:, list(y)], axis=1).sum()) if y else 0 for y in masks], np.int64)
    for rho in (0.0, 1e9, andexec.DIRECT_MP_RHO):  # repair attempt 13: mode 2 picks by column reuse (both sides)
        andexec.lib().pql_set_mp_rho(rho)
        for th in (1, 3):
            for om in (0, 1):
                for pm in (0, 1, 2):
                    c, _ = andexec.direct(cols, k, arr, 3, th, op=0, order_mode=om, par_mode=pm)
                    assert np.array_equal(c, want), (th, om, pm, rho)
                    a, _ = andexec.direct(cols, k, arr, 64, th, op=1, order_mode=om, par_mode=pm)
                    assert np.array_equal(a, want_and), (th, om, pm, rho)
    c, _ = andexec.direct(cols, k, andexec.mask_array([()]), 3, 2, op=0, par_mode=2)  # no detector at all
    assert c.tolist() == [0]
    pl = andexec.AndPlan(masks, n, closure=False, arr=arr)
    c, _ = andexec.run_b2_fused_mp(cols, k, pl, 3, order=andexec.order_from_arr(arr[:len(masks)], "loc"))
    assert np.array_equal(c, want)


def test_fixed_routes_and_bh_comparator():
    """M2 (proposed H-b ablations / design review comparator): fixed routes direct / pairs and the Bh session equal B2 on
    native W2 / W4 sequences."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 40 + 3, 14
    x, raw, cols = make_data(k, n, 0.12, 77)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    b2 = backends.B2Session(c, 2, 8)
    _, cache_b = gen.w4(n, k, b2.counter, b2.moments, cell="t")
    rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
    for sess in (backends.PQLSession(c, 2, 8, 2000, route="direct"), backends.PQLSession(c, 3, 8, 2000, route="pairs"),
                 backends.BhSession(c, 2, 8), backends.BhSession(c, 2, 0, order="loc"), backends.B1Session(c, 1, 0),
                 backends.PQLSession(c, 2, 8, 2000, route="andf", reuse=1),
                 backends.PQLSession(c, 2, 8, 2000, route="andf", reuse=0),
                 backends.B2Session(c, 2, 0, order="nloc", sym=True), backends.B2Session(c, 3, 64, order="nlex")):
        _, cache_p = gen.w4(n, k, sess.counter, sess.moments, cell="t")
        assert cache_b.c == cache_p.c
        rp = gen.w2(n, k, sess.counter, sess.moments, sess.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]


def test_and_prediction_record_uses_target_reads():
    """M2 H-b (iii), the AND route's prediction record = CR x reads of the AND targets the
    executor computes (closure, minus targets known before execution) x W / threads."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 40 + 3, 14
    x, raw, cols = make_data(k, n, 0.12, 78)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    W = cols.shape[1]
    masks = make_masks(n, 4, n_edges=30)
    s = backends.PQLSession(c, 2, 8, 2000, route="andf", reuse=0)
    s.counter(masks[:10])  # fills the store with some targets
    arr = andexec.mask_array(masks)
    pl = andexec.AndPlan(masks, n, arr=arr, threads=2)
    flags, _, _ = s.store.fill(pl)
    want = s.cr * int(andexec.target_weights(pl)[flags == 0].sum()) * W / 2
    del pl
    s.counter(masks)
    route, pred, _ = s.preds[-1]
    assert route == "and" and abs(pred - want) <= 1e-6 * max(1.0, want), (pred, want)
    assert pred != s.cr * int((arr >= 0).sum()) * W / 2 or want == s.cr * int((arr >= 0).sum()) * W / 2


def test_and_prediction_record_independent_count():
    """design review: an independently known read count. Request {0,1} (closure {0},{1},{0,1} stored), then
    {0,1,2}: closure weight 3*1 + 3*2 + 1*3 = 12, cached 1 + 1 + 2 = 4, so 8 detector-column reads; K = 65 -> W = 2,
    16 column-word reads; the record is CR x 16 / threads (CR = single-thread ns per word read)."""
    from pql import backends

    class Cell:
        pass
    k, n = 65, 4
    x, raw, cols = make_data(k, n, 0.3, 79)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    assert cols.shape[1] == 2
    s = backends.PQLSession(c, 2, 8, 2000, route="andf", reuse=0)
    s.counter([(0, 1)])
    s.counter([(0, 1, 2)])
    route, pred, _ = s.preds[-1]
    assert route == "and" and abs(pred - andexec.CR * 16 / 2) < 1e-12, pred


def test_weighted_route_selection_baselines_exact():
    """M2 H-b (iv): the weighted AND route is exact under every kept-parent selection (greedy / B3 / B4 / B8) and
    budget."""
    k, n = 64 * 30 + 5, 16
    x, raw, cols = make_data(k, n, 0.2, 61)
    masks = make_masks(n, 4, n_edges=40)
    rng = np.random.default_rng(3)
    R = 5
    wts = rng.integers(0, 4, size=(R, k))
    want = np.array([[int((wts[r] * (np.bitwise_xor.reduce(x[:, list(y)], axis=1) if y else 0)).sum()) for r in range(R)]
                     for y in masks], np.int64)
    wsm = andexec.shot_major_weights(wts)
    for mode in ("greedy", "B3", "B4", "B8"):
        for beta in (0.0, 2000.0, 1e9):
            pl = andexec.AndPlan(masks, n, threads=2)
            sel = andexec.select(cols, k, pl, 8, beta, cc=0.0, mode=mode)
            got, _ = andexec.run_weighted(cols, k, pl, wsm, R, 8, 2, reuse=1)
            assert np.array_equal(got, want), (mode, beta)
            if mode in ("B4", "B8") and beta == 0.0:
                assert sel["kept"] == 0


def test_native_alg3_post_and_jackknife_byte_identical():
    """H-d / H-c: the compiled Alg. 3 post-processing equals gen.alg3_post byte for byte (every replicate), and the
    native jackknife counts equal the per-mask parity-bit subtraction."""
    from pql.requests import gen
    k, n = 64 * 20 + 7, 18
    x, raw, cols = make_data(k, n, 0.15, 8)
    rnd = random.Random(2)
    support = sorted({tuple(sorted(rnd.sample(range(n), rnd.randint(1, 4)))) for _ in range(40)},
                     key=lambda y: (-len(y), y))
    masks = sorted({b for s in support for b in gen.subsets(s)}, key=lambda y: (len(y), y))
    want, _ = ref.odd_counts_from_b8(raw, n, masks)
    cache = gen.Cache(lambda ms: None)
    cache.c = {y: int(c) for y, c in zip(masks, want)}
    psi_py = gen.alg3_post(support, cache, k)
    order = sorted(support, key=lambda y: (-len(y), y))
    psi_c = andexec.alg3_post_native(order, masks, want, [k], threads=2)
    assert all(psi_c[i, 0] == psi_py[s] for i, s in enumerate(order))  # byte-identical floats
    idx = np.array([0, 5, k - 1, 300])
    jk = andexec.jackknife_counts(cols, andexec.mask_array(masks)[:len(masks)], want, idx, threads=2)
    for j, i in enumerate(idx):
        bit = np.array([int(np.bitwise_xor.reduce(x[i, list(y)])) for y in masks])
        assert np.array_equal(jk[:, j], want - bit)
    kv = [k - 1] * len(idx)
    psi_j = andexec.alg3_post_native(order, masks, jk, kv, threads=3)
    for j in range(len(idx)):
        c2 = gen.Cache(lambda ms: None)
        c2.c = {y: int(c) for y, c in zip(masks, jk[:, j])}
        pj = gen.alg3_post(support, c2, k - 1)
        assert all(psi_j[i, j] == pj[s] for i, s in enumerate(order))


@pytest.mark.parametrize("th", [1, 3])
def test_r14_moment_retention_and_cocount_exact(th):
    """Repair attempt 14: moment reuse, moments from retained parities and co-counting return exact AND counts on a
    W2-shaped level sequence (and on misses, non-canonical rows and shuffled orders); the routes are the intended ones."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.2, 97)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    par = lambda ms: np.array([int((np.sum(x[:, list(y)], axis=1) % 2).sum()) for y in ms], np.int64)
    singles = [(a,) for a in range(n - 1)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (a + b) % 3 == 0]
    pset = set(pairs)
    tri = sorted({(a, b, d) for (a, b) in pairs for d in range(b + 1, n) if (a, d) in pset and (b, d) in pset})
    quad = sorted({t + (d,) for t in tri for d in range(t[2] + 1, n) if all((u, d) in pset for u in t)})[:40]
    assert len(tri) > 10 and len(quad) > 3
    final = sorted(set(quad[::2] + tri[::3] + pairs[::2] + [(a,) for a in range(n)]), key=lambda y: (-len(y), y))
    for co in (False, True):
        s = backends.PQLSession(c, th, 8, 2000, route="v4", momret=True, cocount=co)
        assert np.array_equal(s.counter(singles + pairs), par(singles + pairs))
        assert np.array_equal(s.moments(pairs), andc(pairs))
        assert s._lvl and s._co_on == co
        assert np.array_equal(s.counter(tri), par(tri))
        assert np.array_equal(s.moments(tri), andc(tri))
        assert np.array_equal(s.counter(quad), par(quad))
        assert np.array_equal(s.moments(quad), andc(quad))
        assert np.array_equal(s.counter([(n - 1,)]), par([(n - 1,)]))
        assert np.array_equal(s.moments(final), andc(final))
        miss = [(0, 5, 9, 13, 17), (2, 3)]  # not retained (weight 5) / maybe retained
        assert np.array_equal(s.moments(miss + final[:7]), andc(miss + final[:7]))
        rnd = random.Random(5)
        sh = list(final)
        rnd.shuffle(sh)
        assert np.array_equal(s.moments(sh), andc(sh))
        rev = [tuple(reversed(y)) for y in final[:20]]  # non-canonical rows: never matched, counted
        assert np.array_equal(s.moments(rev), andc(final[:20]))
        routes = [cl[0] for cl in s.calls]
        assert "mom_from_par" in routes or "mom_r14_part" in routes
        assert "mom_store" in routes
        assert ("gated_co" in routes) == co
    for co in (False, True):  # the estimators end to end against B2
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, 8, 2000, route="v4", momret=True, cocount=co)
        rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
        rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, 8, 2000, route="v4", momret=True, cocount=co)
        lb, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
        lp, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
        assert cb.c == cp.c


@pytest.mark.parametrize("th", [1, 3])
def test_r15_lean_moment_reuse_exact(th):
    """Repair attempt 15: lean moment reuse (new-level moment calls by the usual route, strict-suffix pair moments
    positionally from the preceding parity call, other calls from retained moments) is exact, incl. misses, shuffled and
    non-canonical rows, and end to end on W2 / W4 against B2."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.2, 98)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    par = lambda ms: np.array([int((np.sum(x[:, list(y)], axis=1) % 2).sum()) for y in ms], np.int64)
    singles = [(a,) for a in range(n - 1)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (a + b) % 3 == 0]
    pset = set(pairs)
    tri = sorted({(a, b, d) for (a, b) in pairs for d in range(b + 1, n) if (a, d) in pset and (b, d) in pset})
    final = sorted(set(tri[::3] + pairs[::2] + [(a,) for a in range(n)]), key=lambda y: (-len(y), y))
    s = backends.PQLSession(c, th, 8, 1 << 24, route="v4", momret="lean")  # retention budget large enough
    assert np.array_equal(s.counter(singles + pairs), par(singles + pairs))
    assert np.array_equal(s.moments(pairs), andc(pairs))
    assert s.calls[-1][0] == "mom_from_parity"  # the strict suffix of the preceding parity call
    assert np.array_equal(s.counter(tri), par(tri))
    assert np.array_equal(s.moments(tri), andc(tri))
    assert np.array_equal(s.counter([(n - 1,)]), par([(n - 1,)]))
    assert np.array_equal(s.moments(final), andc(final))
    assert s.calls[-1][0] in ("mom_store", "mom_store_part")
    miss = [(0, 5, 9, 13, 17), (2, 4)]
    assert np.array_equal(s.moments(miss + final[:7]), andc(miss + final[:7]))
    sh = list(final)
    random.Random(6).shuffle(sh)
    assert np.array_equal(s.moments(sh), andc(sh))
    rev = [tuple(reversed(y)) for y in final[:20]]
    assert np.array_equal(s.moments(rev), andc(final[:20]))
    b2 = backends.B2Session(c, th, 8)
    pq = backends.PQLSession(c, th, 8, 2000, route="v4", momret="lean")
    rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
    rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
    assert rb[2].c == rp[2].c and rb[1] == rp[1]
    b2 = backends.B2Session(c, th, 8)
    pq = backends.PQLSession(c, th, 8, 2000, route="v4", momret="lean")
    lb, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
    lp, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
    assert cb.c == cp.c


@pytest.mark.parametrize("th", [1, 3])
def test_r18_qg_identities_exact(th):
    """Repair attempt 18: triple moments from pair summaries q and quadruple moments from triple summaries g (design review
    #4) equal the direct AND counts; missing dependencies fall back; W2 / W4 end to end against B2."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.25, 99)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    par = lambda ms: np.array([int((np.sum(x[:, list(y)], axis=1) % 2).sum()) for y in ms], np.int64)
    singles = [(a,) for a in range(n)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (a + b) % 3 == 0]
    pset = set(pairs)
    tri = sorted({(a, b, d) for (a, b) in pairs for d in range(b + 1, n) if (a, d) in pset and (b, d) in pset})
    tset = set(tri)
    quad = sorted({t + (d,) for t in tri for d in range(t[2] + 1, n)
                   if all(tuple(sorted(set(t + (d,)) - {u})) in tset for u in t + (d,))})
    extra = [(0, 1, 2), (1, 2, 4)]  # their pairs are not all retained: fall back
    tri2 = sorted(set(tri + extra))
    s = backends.PQLSession(c, th, 8, 1 << 24, route="v4", momret="lean", qg=True)
    assert np.array_equal(s.counter(singles + pairs), par(singles + pairs))
    assert np.array_equal(s.moments(pairs), andc(pairs))
    assert np.array_equal(s.counter(tri2), par(tri2))
    assert np.array_equal(s.moments(tri2), andc(tri2))
    assert s.calls[-1][0] == "mom_qg_part"
    assert np.array_equal(s.counter(quad), par(quad))
    assert np.array_equal(s.moments(quad), andc(quad))
    assert "mom_qg" in [cl[0] for cl in s.calls]
    for wl in ("W2", "W4"):
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, 8, 1 << 24, route="v4", momret="lean", qg=True)
        if wl == "W2":
            rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
            rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
            assert rb[2].c == rp[2].c and rb[1] == rp[1]
        else:
            lb, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
            lp, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
            assert cb.c == cp.c


@pytest.mark.parametrize("th", [1, 3])
@pytest.mark.parametrize("route,kw", [("direct", {}), ("pairs", {}), ("trie", {}), ("proj", {}),
                                      ("andf", {"reuse": 1}), ("andf", {"reuse": 0}),
                                      ("b2", {"b2_order": "nloc"}), ("b2", {"b2_order": "nlex"}),
                                      ("b2", {"b2_order": "lex"}), ("b2", {"b2_order": "loc"}),
                                      ("b2", {"b2_order": "walk"})])
def test_f1_scalar_layer_on_fixed_routes_exact(th, route, kw):
    """Freeze amendment F1: the lean scalar-reuse layer runs in front of the fixed routes and of route b2 (B2 + scalar
    cache); answers stay exact end to end on W2 / W4 against B2, and reuse happens (store hits / positional moments)."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * 20 + 9, 30
    x, raw, cols = make_data(k, n, 0.2, 99)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    for blk in (8, 0) if route == "b2" else (8,):
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, blk, 1 << 24, route=route, momret="lean", **kw)
        rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
        rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
        assert rb[2].c == rp[2].c and rb[1] == rp[1]
        labels = {cc[0] for cc in pq.calls}
        assert labels & {"mom_store", "mom_store_part", "mom_from_parity"}, labels
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, blk, 1 << 24, route=route, momret="lean", **kw)
        lb, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
        lp, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
        assert cb.c == cp.c
    off = backends.PQLSession(c, th, 8, 1 << 24, route=route, momret=False, **kw)
    assert not off._v4l


@pytest.mark.parametrize("route", ["v4", "direct", "proj", "trie", "andf", "b2"])
def test_f1_unsorted_retained_singletons_and_deferred_parities(route):
    """Freeze review F1 R1: (a) a retained moment call whose rows are not weight-sorted must not set a singleton count
    from a pair's answer; (b) with W large enough for the moments-from-subset-parities gate, deferred parity retention
    (also next to route proj's own parity store) answers later moment calls exactly."""
    from pql import backends

    class Cell:
        pass
    k, n = 64 * 3000 + 7, 16
    x, raw, cols = make_data(k, n, 0.15, 101)
    x[:, 1] = True
    x[:, 2] = False
    cols = layout.bool_to_columns(x)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    andc = lambda ms: np.array([int(np.all(x[:, list(y)], axis=1).sum()) for y in ms], np.int64)
    par = lambda ms: np.array([int((np.sum(x[:, list(y)], axis=1) % 2).sum()) for y in ms], np.int64)
    s = backends.PQLSession(c, 1, 8, 1 << 24, route=route, momret="lean")
    q = [(0,), (1, 2), (3,), (4, 5)]
    assert np.array_equal(s.moments(q), andc(q))
    assert np.array_equal(s.moments([(1,)]), andc([(1,)]))
    assert np.array_equal(s.moments([(2,), (1,)]), andc([(2,), (1,)]))
    s = backends.PQLSession(c, 1, 8, 1 << 24, route=route, momret="lean")
    singles = [(a,) for a in range(n)]
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    tri = [(a, b, d) for a in range(n) for b in range(a + 1, n) for d in range(b + 1, n) if (a + b + d) % 4 == 0]
    assert np.array_equal(s.counter(singles + pairs + tri), par(singles + pairs + tri))
    m1 = tri[::2] + pairs[::3]
    assert np.array_equal(s.moments(m1), andc(m1))
    assert s._mfp_possible()
    m2 = [y for y in reversed(tri)] + pairs[1::5]
    assert np.array_equal(s.moments(m2), andc(m2))
    assert np.array_equal(s.moments(m1), andc(m1))
    labels = [cc[0] for cc in s.calls]
    assert any(l.startswith("mom_from_parities") or l.startswith("mom_store") for l in labels), labels


@pytest.mark.parametrize("th", [1, 3])
@pytest.mark.parametrize("words", [21, 3000])
def test_r19_route_choice_exact(th, words):
    """Repair attempt 19 (pair ratio, deferred pair retention, AND-route read bound, flush-aware moments from parities)
    stays exact end to end on W2 / W4 against B2, at a width below and above the moments-from-parities gate."""
    from pql import backends
    from pql.requests import gen

    class Cell:
        pass
    k, n = 64 * words + 5, 60
    x, raw, cols = make_data(k, n, 0.05, 105)
    c = Cell(); c.k, c.n, c.cols, c.raw = k, n, cols, np.packbits(x, axis=1, bitorder="little")
    for wl in ("W2", "W4"):
        b2 = backends.B2Session(c, th, 8)
        pq = backends.PQLSession(c, th, 8, 8 << 20, route="v4", r19=True)
        if wl == "W2":
            rb = gen.w2(n, k, b2.counter, b2.moments, b2.pair_moments, cell="t")
            rp = gen.w2(n, k, pq.counter, pq.moments, pq.pair_moments, cell="t")
            assert rb[2].c == rp[2].c and rb[1] == rp[1]
        else:
            lb, cb = gen.w4(n, k, b2.counter, b2.moments, cell="t")
            lp, cp = gen.w4(n, k, pq.counter, pq.moments, cell="t")
            assert cb.c == cp.c
    assert backends.PQLSession(c, th, 8, 8 << 20, route="v4").r19 is backends.R19


def test_r19a_pair_worth_dets_identical():
    """Repair 19 (a'): pair_worth with the caller's O(M) detector set decides exactly as with np.unique."""
    rng = np.random.default_rng(7)
    k, n = 64 * 40, 90
    x, raw, cols = make_data(k, n, 0.05, 107)
    rate = np.bitwise_count(cols).sum(1).astype(np.float64) / k
    for m in (999, 1500, 4000):
        a = np.sort(rng.choice(n, (m, 2), replace=True), axis=1).astype(np.int32)
        a = a[a[:, 0] != a[:, 1]]
        dets = np.flatnonzero(np.bincount(a[:, :2].ravel(), minlength=n))
        for ratio in (0.5, 0.9, 5.0):
            for cc in (None, cols):
                e1, e2 = {}, {}
                r1 = andexec.pair_worth(a, rate, k, cols.shape[1], 3, ratio=ratio, cols=cc, out=e1)
                r2 = andexec.pair_worth(a, rate, k, cols.shape[1], 3, ratio=ratio, cols=cc, out=e2, dets=dets)
                assert r1 == r2 and e1 == e2
