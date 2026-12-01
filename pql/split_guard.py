"""Split guard (prereg/SPLIT.md rule 2): refuses sealed or reserve members and paths until the engine + model freeze is
recorded in prereg/FREEZE.md (which does not exist in Phase 0). Used by every extraction and every data read."""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEALED_R2 = {"Z/sample_11", "Z/sample_20", "Z/sample_22", "Z/sample_63", "Z/sample_73", "Z/sample_75", "Z/sample_85",
             "Z/sample_98", "X/sample_03", "X/sample_09", "X/sample_23", "X/sample_49", "X/sample_50", "X/sample_70",
             "X/sample_85", "X/sample_96"}
RESERVE_R2 = {"Z/sample_25", "X/sample_95"}
SEALED_STIM = ("S2_", "S3_", "reserve_")


def frozen() -> bool:
    return os.path.exists(os.path.join(ROOT, "prereg", "FREEZE.md"))


def is_sealed_name(name: str) -> bool:
    """Zip member name or any path containing one (relative paths are resolved against the working directory)."""
    p = name.replace("\\", "/")
    if not p.startswith("google_") and not os.path.isabs(p):
        p = os.path.realpath(p).replace("\\", "/")
    elif os.path.isabs(p):
        p = os.path.realpath(p).replace("\\", "/")
    parts = p.split("/")
    if any(part.startswith(SEALED_STIM) for part in parts):
        return True
    if "/sealed/" in p or p.startswith("sealed/"):
        return True
    if "google_105Q_surface_code_d3_d5_d7/d7_" in p and "/X/" in p.split("google_105Q_surface_code_d3_d5_d7/", 1)[1]:
        return True
    if "google_72Q_repetition_code_d29/" in p:
        rest = p.split("google_72Q_repetition_code_d29/", 1)[1].split("/")
        if len(rest) >= 2 and f"{rest[0]}/{rest[1]}" in SEALED_R2 | RESERVE_R2:
            return True
    return False


def check(name_or_path: str) -> str:
    if is_sealed_name(name_or_path) and not frozen():
        raise PermissionError(f"split guard: sealed/reserve data before freeze: {name_or_path}")
    return name_or_path
