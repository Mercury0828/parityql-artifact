"""M2 datasets (prereg/M2.md §1). Names -> pql.d1.load specs. Tuning names keep their M1 spelling (and M1's S1 / S4
cell names), so M2's tuning rows are comparable with M1's. Sealed specs open only through the split guard after
prereg/FREEZE.md."""
from pql import split_guard

R1 = "google_105Q_surface_code_d3_d5_d7"
SPECS = {
    # tuning (M1-A1 items)
    "R1-d7Z-r13": f"inst:{R1}/d7_at_q6_7/Z/r13",
    "R1-d7Z-pool7": "pool:7:Z:7",
    "R2-Z64": "r2:Z/sample_64",
    "S1": "stim:S1_p0.001",
    "S4": "stim:S4_p0.001",
    # tuning (added in M2, prereg/M2.md §1)
    "R1-d5Z-r13": f"inst:{R1}/d5_at_q6_5/Z/r13",
    "S1-p002": "stim:S1_p0.002",
    # sealed
    "R1-d7X-r13": f"inst:{R1}/d7_at_q6_7/X/r13",
    "R1-d7X-pool7": "pool:7:X:7",
    "S2": "stim:S2_d15",
    "S2-K1e7": "stim:S2_d15_K1e7",
    "S3": "stim:S3_d21",
}
for _s in sorted(split_guard.SEALED_R2):
    SPECS["R2-" + _s.replace("/sample_", "")] = "r2:" + _s

# reserve + supplementary cell (prereg/M2.md F7 confirmation order; generated / fetched only after the fixed-76
# confirmation of the frozen method): R2 Z/sample_25, X/sample_95 (W1 / W3); Stim d = 17 seed 1701 (W1-W4, inclusion
# rule); supplementary sealed d = 21 W1 stress cell, seed 2102. Never part of the fixed 76 or of SEALED.
RESERVE = {"R2-Z25": "r2:Z/sample_25", "R2-X95": "r2:X/sample_95", "S5": "stim:reserve_d17", "S3s": "stim:S3_d21_s2102"}
SPECS.update(RESERVE)

SEALED = {"R1-d7X-r13", "R1-d7X-pool7", "S2", "S2-K1e7", "S3"} | {"R2-" + s.replace("/sample_", "")
                                                                   for s in split_guard.SEALED_R2}
M1_NAMES = {"S1": "S1_p0.001", "S4": "S4_p0.001"}

# workloads per dataset (prereg/M2.md §1 table; W2 / W4 then filtered by the inclusion rule)
WORKLOADS = {n: ("W1", "W3") if n.startswith("R2-") or n == "S2-K1e7" else ("W1", "W2", "W3", "W4") for n in SPECS}
WORKLOADS["S3s"] = ("W1",)


def cell_name(name, loaded_name):
    return M1_NAMES.get(name, loaded_name)
