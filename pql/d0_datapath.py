"""D0 data-path checks (derisk/PREREG.md): CRC log complete, sizes vs the central directory, detector counts from the
circuits (28,056 for every R2 sample), and pql.layout vs stim.read_shot_data_file bit for bit on one R1 and one R2
member plus one Stim cell. Writes derisk/results/D0_datapath.json."""
import glob
import json
import os
import sys

import numpy as np
import stim

from pql import layout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.expanduser("~/data/tuning")


def check_member(dirpath):
    c = stim.Circuit.from_file(os.path.join(dirpath, "circuit_noisy_si1000.stim"))
    n = c.num_detectors
    p = os.path.join(dirpath, "detection_events.b8")
    ours, k = layout.b8_to_columns(p, n)
    theirs = stim.read_shot_data_file(path=p, format="b8", num_detectors=n)  # (K, N) bool
    ref = layout.bool_to_columns(theirs)
    return dict(dir=dirpath.replace(T, "~/data/tuning"), num_detectors=n, shots=int(k),
                bytes=os.path.getsize(p), bit_exact=bool(np.array_equal(ours, ref)),
                shots_from_size=os.path.getsize(p) // ((n + 7) // 8))


def main():
    out = {}
    sel = json.load(open(os.path.join(ROOT, "data/zip_index/sel105_tuning.json"))) + \
        json.load(open(os.path.join(ROOT, "data/zip_index/sel29_tuning.json")))
    log = {}
    for line in open(os.path.join(T, "FETCH_LOG.jsonl")):
        r = json.loads(line)
        log[r["name"]] = r
    missing = [e["name"] for e in sel if e["name"] not in log]
    bad = [e["name"] for e in sel if e["name"] in log and (log[e["name"]]["crc32"] != e["crc32"] or
                                                          os.path.getsize(os.path.join(T, e["name"])) != e["usize"])]
    out["members_expected"] = len(sel)
    out["members_missing"] = missing[:20]
    out["n_missing"] = len(missing)
    out["members_crc_or_size_mismatch"] = bad
    r2 = {}
    for d in sorted(glob.glob(os.path.join(T, "google_72Q_repetition_code_d29/*/sample_*"))):
        c = stim.Circuit.from_file(os.path.join(d, "circuit_noisy_si1000.stim"))
        r2[d.replace(T, "~")] = c.num_detectors
    out["r2_detector_counts"] = r2
    checks = [os.path.join(T, "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/Z/r13"),
              os.path.join(T, "google_72Q_repetition_code_d29/Z/sample_64"),
              os.path.join(T, "stim/S1_p0.001")]
    out["bit_exact_vs_stim"] = [check_member(c) for c in checks]
    out["H0_datapath_pass"] = (not missing and not bad and all(v == 28056 for v in r2.values())
                               and all(x["bit_exact"] for x in out["bit_exact_vs_stim"]))
    os.makedirs(os.path.join(ROOT, "derisk/results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "derisk/results/D0_datapath.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
