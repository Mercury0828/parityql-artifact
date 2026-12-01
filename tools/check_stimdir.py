"""Check a generated Stim cell directory before reuse: metadata (code, distance, rounds = distance, p = 0.001,
K = 10^6, seed), detection-data size, circuit hash, non-empty DEM. Exit 1 on any mismatch.
Usage: python tools/check_stimdir.py DIR DISTANCE SEED"""
import hashlib, json, os, sys

d, dist, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = json.load(open(f"{d}/metadata.json"))
ok = (m["code"], m["distance"], m["rounds"], m["p"], m["shots"], m["seed"]) == ("surface", dist, dist, 0.001, 1000000, seed)
ok = ok and os.path.getsize(f"{d}/detection_events.b8") == m["shots"] * ((m["num_detectors"] + 7) // 8)
ok = ok and hashlib.sha256(open(f"{d}/circuit_noisy_si1000.stim", "rb").read()).hexdigest() == m["circuit_sha256"]
ok = ok and os.path.getsize(f"{d}/error_model.dem") > 0
print("ok" if ok else "MISMATCH", d)
sys.exit(0 if ok else 1)
