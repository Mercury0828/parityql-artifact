"""Fetch the sealed real-data members (prereg/SPLIT.md, prereg/M2.md §1) by HTTP range requests into ~/data/sealed/,
CRC32-checked (pql/zipremote.py), only after prereg/FREEZE.md exists (the split guard refuses otherwise).

Selection (fixed here, before the freeze; built from the Phase-0 central-directory indexes data/zip_index/cd*.json):
- R1: every member under google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/ whose file name is one the tuning selection
  fetched for d7_at_q6_7/Z/ (circuits, metadata, detection_events.b8, the decoder DEMs) — instance r13 and the pooled
  r = 7 cell are built from these;
- R2: for the 16 sealed samples of SPLIT.md, the same files the tuning samples have (relative paths of
  sel29_tuning.json's members under their sample directory). The 2 reserve samples are NOT fetched.

Usage (WSL, PYTHONPATH=.):
  python -m pql.fetch_sealed plan            # names, counts and sizes from the index only (no network, no data)
  python -m pql.fetch_sealed fetch           # after prereg/FREEZE.md: range-fetch + CRC check, resumable
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pql import split_guard, zipremote
from pql.d1 import ROOT

BASE = "https://zenodo.org/api/records/13273331/files/{}/content"
IDX = os.path.join(ROOT, "data", "zip_index")
DEST = os.path.join(os.path.expanduser("~"), "data", "sealed")
R1Z, R1X = "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/", "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/"
R2 = "google_72Q_repetition_code_d29/"


def _rel_names_r1():
    """File names (relative to the r<k>/ directory) the tuning selection took for d7 Z."""
    sel = json.load(open(os.path.join(IDX, "sel105_tuning.json")))
    return {e["name"][len(R1Z):].split("/", 1)[1] for e in sel if e["name"].startswith(R1Z)}


def _rel_names_r2():
    sel = json.load(open(os.path.join(IDX, "sel29_tuning.json")))
    return {e["name"][len(R2):].split("/", 2)[2] for e in sel if e["name"].startswith(R2)}


def selection():
    """[(zip name, [central-directory entries])] of the sealed members, R1 then R2."""
    out = []
    rel1 = _rel_names_r1()
    cd = json.load(open(os.path.join(IDX, "cd105.json")))
    r1 = [e for e in cd if e["name"].startswith(R1X) and not e["name"].endswith("/")
          and e["name"][len(R1X):].split("/", 1)[-1] in rel1]
    out.append(("google_105Q_surface_code_d3_d5_d7.zip", r1))
    rel2 = _rel_names_r2()
    cd = json.load(open(os.path.join(IDX, "cd29.json")))
    r2 = []
    for e in cd:
        if not e["name"].startswith(R2) or e["name"].endswith("/"):
            continue
        parts = e["name"][len(R2):].split("/", 2)
        if len(parts) == 3 and f"{parts[0]}/{parts[1]}" in split_guard.SEALED_R2 and parts[2] in rel2:
            r2.append(e)
    out.append(("google_72Q_repetition_code_d29.zip", r2))
    for _, sel in out:  # every member must be classified sealed (and none reserve) by the guard's own rule
        for e in sel:
            assert split_guard.is_sealed_name(e["name"]), e["name"]
            p = e["name"][len(R2):].split("/") if e["name"].startswith(R2) else None
            assert not (p and f"{p[0]}/{p[1]}" in split_guard.RESERVE_R2), e["name"]
    return out


def plan():
    tot = 0
    for z, sel in selection():
        n = sum(e["usize"] for e in sel)
        tot += n
        dirs = sorted({e["name"].split("/")[3] if z.startswith("google_105") else
                       "/".join(e["name"].split("/")[1:3]) for e in sel})
        print(f"{z}: {len(sel)} members, {n / 1e9:.2f} GB uncompressed; {len(dirs)} directories: "
              f"{', '.join(dirs[:20])}{' …' if len(dirs) > 20 else ''}")
    print(f"total {tot / 1e9:.2f} GB")


def fetch():
    if not split_guard.frozen():
        raise SystemExit("REFUSED: prereg/FREEZE.md does not exist (SPLIT.md rule 2)")
    os.makedirs(DEST, exist_ok=True)
    log = os.path.join(DEST, "FETCH_LOG.jsonl")
    done = set()
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done.add((r["name"], r["crc32"]))
    lock = threading.Lock()
    for z, sel in selection():
        url = BASE.format(z)
        todo = [e for e in sel if not ((e["name"], e["crc32"]) in done
                                       and os.path.exists(os.path.join(DEST, e["name"]))
                                       and os.path.getsize(os.path.join(DEST, e["name"])) == e["usize"])]
        todo.sort(key=lambda e: -e["csize"])

        def one(e):
            t = time.time()
            r = zipremote.extract(url, e, os.path.join(DEST, e["name"]))
            r["secs"], r["zip"] = round(time.time() - t, 2), z
            with lock, open(log, "a") as f:
                f.write(json.dumps(r) + "\n")
            return e["name"]
        with ThreadPoolExecutor(max_workers=int(os.environ.get("FETCH_WORKERS", "8"))) as ex:
            for i, name in enumerate(ex.map(one, todo)):
                if i % 50 == 0:
                    print(i, len(todo), name, flush=True)
        print("FETCH_DONE", z, len(sel), flush=True)


if __name__ == "__main__":
    {"plan": plan, "fetch": fetch}[sys.argv[1]]()
