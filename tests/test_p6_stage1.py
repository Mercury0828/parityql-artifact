"""F11 note 2: the P6 stage-1 decision point (tools/m2_p6_stage1.py) on synthetic inputs."""
import json, os, subprocess, sys

import pytest

TOOL = os.path.join(os.path.dirname(__file__), "..", "tools", "m2_p6_stage1.py")


def _row(cell, wl, med, settle=0.01):
    return dict(cell=cell, wl=wl, median=med, aliases={}, wall=10.0, utc_end="2026-12-01T00:00:20", settle_s=settle)


def _run(tmp_path, a, b, load_a=20.0, load_b=20.0):
    d = tmp_path / "derisk" / "results" / "M2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "timed_ta.json").write_text(json.dumps(a))
    (d / "timed_tb.json").write_text(json.dumps(b))
    hl = tmp_path / "hl.csv"
    lines = ["utc,total_pct,wsl_pct,busy"]
    for s in range(10, 21):  # A's window (its stage ends 00:00:20, wall 10 s); B's uses the same window
        lines.append(f"2026-12-01T00:00:{s:02d}.0Z,{load_a if s % 2 else load_b},0,")
    hl.write_text("\n".join(lines) + "\n")
    p = subprocess.run([sys.executable, os.path.abspath(TOOL), "ta", "tb", str(hl)], cwd=tmp_path,
                       capture_output=True, text=True)
    vf = d / "p6_stage1_void.txt"
    return p.returncode, (vf.read_text().split() if vf.exists() else None), p.stdout


GOOD = {"v20|b256": 5.9e-3, "B2|b0": 5.8e-3, "v20|b1024": 5.4e-3, "B2|b1024": 5.33e-3}
BAD = dict(GOOD, **{"v20|b1024": 5.6e-3})  # 1.05 > 1.03


def A(med, **kw):
    return {"rows": [_row("S4", "W1", med, **kw)]}


BMED = {"v16|b256": 0.65, "v19|b1024": 1.07, "v20|b256": 0.70, "v20|b1024": 0.66, "B2|b256": 1.05}
B = {"rows": [_row("S1-p002", "W4", BMED)]}


def test_pass(tmp_path):
    assert _run(tmp_path, A(GOOD), B)[:2] == (0, [])


def test_valid_failure_not_erased_by_void_b(tmp_path):
    # A valid with overhead 1.05, B VOID (settle timeout): the valid failure decides
    rc, voids, out = _run(tmp_path, A(BAD), {"rows": [_row("S1-p002", "W4", B["rows"][0]["median"], settle=-1)]})
    assert rc == 1, out


def test_void_b_only_rerun(tmp_path):
    rc, voids, out = _run(tmp_path, A(GOOD), {"rows": [_row("S1-p002", "W4", B["rows"][0]["median"], settle=-1)]})
    assert rc == 3 and voids == ["b"], out


def test_settle_timeout_voids_a(tmp_path):
    rc, voids, out = _run(tmp_path, A(GOOD, settle=-1), B)
    assert rc == 3 and voids == ["a"], out


def test_host_load_voids(tmp_path):
    rc, voids, out = _run(tmp_path, A(GOOD), B, load_a=80.0, load_b=80.0)
    assert rc == 3 and voids == ["a", "b"], out


@pytest.mark.parametrize("bad", ["not_reached", "empty", "wrong_item"])
def test_incomplete_input_stops(tmp_path, bad):
    b = {"not_reached": ["S1-p002:W4"], "rows": []} if bad != "wrong_item" else {"rows": [_row("S1", "W4", {})]}
    if bad == "empty":
        b = {"rows": []}
    assert _run(tmp_path, A(GOOD), b)[0] == 2


@pytest.mark.parametrize("lab", ["v16|b256", "v19|b1024", "v20|b256", "v20|b1024"])
def test_b_labels_required(tmp_path, lab):
    med = {k: v for k, v in BMED.items() if k != lab}
    assert _run(tmp_path, A(GOOD), {"rows": [_row("S1-p002", "W4", med)]})[0] == 2
    r = _row("S1-p002", "W4", BMED)
    r["aliases"] = {lab: "v16|b256" if lab != "v16|b256" else "v20|b256"}
    assert _run(tmp_path, A(GOOD), {"rows": [r]})[0] == 2
