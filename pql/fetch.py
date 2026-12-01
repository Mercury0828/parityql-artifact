"""Fetch the pre-registered tuning members (data/zip_index/sel*_tuning.json) by HTTP range requests into
~/data/tuning/<member path>, CRC32-checked (pql/zipremote.py). Resumable: members already present with the right size
and a recorded CRC are skipped. Appends one JSON line per member to ~/data/tuning/FETCH_LOG.jsonl.
Refuses any member that prereg/SPLIT.md marks sealed (R1 d7 X basis, the sealed / reserve R2 samples)."""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zipremote
from pql.split_guard import is_sealed_name as is_sealed

BASE = "https://zenodo.org/api/records/13273331/files/{}/content"
SEALED_R2 = {"Z/sample_11", "Z/sample_20", "Z/sample_22", "Z/sample_63", "Z/sample_73", "Z/sample_75", "Z/sample_85",
             "Z/sample_98", "X/sample_03", "X/sample_09", "X/sample_23", "X/sample_49", "X/sample_50", "X/sample_70",
             "X/sample_85", "X/sample_96", "Z/sample_25", "X/sample_95"}


def _old_is_sealed(name):
    p = name.split("/")
    if p[0] == "google_105Q_surface_code_d3_d5_d7" and len(p) > 2 and p[1].startswith("d7_") and p[2] == "X":
        return True
    if p[0] == "google_72Q_repetition_code_d29" and len(p) > 2 and f"{p[1]}/{p[2]}" in SEALED_R2:
        return True
    return False


def main(sel_json, zipname, dest_root):
    sel = json.load(open(sel_json))
    url = BASE.format(zipname)
    log = os.path.join(dest_root, "FETCH_LOG.jsonl")
    done = set()
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done.add((r["name"], r["crc32"]))
    lock = threading.Lock()
    todo = []
    for e in sel:
        if is_sealed(e["name"]):
            raise SystemExit(f"REFUSED sealed member {e['name']}")
        dest = os.path.join(dest_root, e["name"])
        if (e["name"], e["crc32"]) in done and os.path.exists(dest) and os.path.getsize(dest) == e["usize"]:
            continue
        todo.append(e)
    todo.sort(key=lambda e: -e["csize"])

    def one(e):
        dest = os.path.join(dest_root, e["name"])
        t = time.time()
        r = zipremote.extract(url, e, dest)
        r["secs"] = round(time.time() - t, 2)
        r["zip"] = zipname
        with lock:
            with open(log, "a") as f:
                f.write(json.dumps(r) + chr(10))
        return e["name"]

    with ThreadPoolExecutor(max_workers=int(os.environ.get("FETCH_WORKERS", "8"))) as ex:
        for i, name in enumerate(ex.map(one, todo)):
            if i % 100 == 0:
                print(i, len(todo), name, flush=True)
    print("FETCH_DONE", zipname, len(sel))


if __name__ == "__main__":
    main(*sys.argv[1:4])
