"""Stim data generation for S1-S4 (pinned seeds in prereg/SPLIT.md) with SI1000 noise as defined in derisk/PREREG.md.

Usage: python pql/stimgen.py <out_dir> <code: surface|repetition> <d> <r> <p> <shots> <seed>
Writes circuit_noisy_si1000.stim, error_model.dem (decompose_errors=False), detection_events.b8, metadata.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import stim

TWO_Q = {"CX", "CY", "CZ", "CNOT", "ZCX", "ZCZ", "XCX", "SWAP", "ISWAP", "SQRT_XX", "SQRT_ZZ"}
ONE_Q = {"H", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "X", "Y", "Z", "I", "H_YZ", "H_XY",
         "C_XYZ", "C_ZYX"}
RESETS = {"R": "X_ERROR", "RZ": "X_ERROR", "RX": "Z_ERROR", "RY": "X_ERROR"}
MEAS = {"M": "X_ERROR", "MZ": "X_ERROR", "MX": "Z_ERROR", "MY": "X_ERROR", "MR": "X_ERROR", "MRZ": "X_ERROR",
        "MRX": "Z_ERROR"}


def si1000(clean: stim.Circuit, p: float) -> stim.Circuit:
    nq = clean.num_qubits
    out = stim.Circuit()
    moment: list[stim.CircuitInstruction] = []

    def flush():
        if not moment:
            return
        used, has_mr = set(), False
        pre, body, post = stim.Circuit(), stim.Circuit(), stim.Circuit()
        for ins in moment:
            name = ins.name
            qs = [t.value for t in ins.targets_copy() if t.is_qubit_target]
            if name in MEAS:
                pre.append(MEAS[name], qs, 5 * p)
                has_mr = True
            body.append(ins)
            if name in TWO_Q:
                post.append("DEPOLARIZE2", qs, p)
            elif name in ONE_Q:
                post.append("DEPOLARIZE1", qs, p / 10)
            elif name in RESETS:
                post.append(RESETS[name], qs, 2 * p)
                has_mr = True
            elif name in ("MR", "MRZ", "MRX"):
                post.append(RESETS["RX" if name == "MRX" else "R"], qs, 2 * p)
            used.update(qs)
        idle = [q for q in range(nq) if q not in used]
        if idle:
            post.append("DEPOLARIZE1", idle, 2 * p if has_mr else p / 10)
        out.__iadd__(pre)
        out.__iadd__(body)
        out.__iadd__(post)
        moment.clear()

    for ins in clean.flattened():
        if ins.name == "TICK":
            flush()
            out.append("TICK")
        elif ins.name in ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"):
            flush()
            out.append(ins)
        else:
            moment.append(ins)
    flush()
    return out


def main(out_dir, code, d, r, p, shots, seed):
    d, r, shots, seed, p = int(d), int(r), int(shots), int(seed), float(p)
    task = "surface_code:rotated_memory_z" if code == "surface" else "repetition_code:memory"
    clean = stim.Circuit.generated(task, distance=d, rounds=r)
    noisy = si1000(clean, p)
    os.makedirs(out_dir, exist_ok=True)
    cpath = os.path.join(out_dir, "circuit_noisy_si1000.stim")
    noisy.to_file(cpath)
    dem = noisy.detector_error_model(decompose_errors=False)
    dem.to_file(os.path.join(out_dir, "error_model.dem"))
    tmp = os.path.join(out_dir, "detection_events.b8.part")
    noisy.compile_detector_sampler(seed=seed).sample_write(shots, filepath=tmp, format="b8")
    os.replace(tmp, os.path.join(out_dir, "detection_events.b8"))
    meta = dict(code=code, task=task, distance=d, rounds=r, p=p, shots=shots, seed=seed, stim=stim.__version__,
                num_detectors=noisy.num_detectors, noise="SI1000 (derisk/PREREG.md)",
                circuit_sha256=hashlib.sha256(open(cpath, "rb").read()).hexdigest())
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(*sys.argv[1:8])
