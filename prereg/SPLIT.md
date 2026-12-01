# prereg/SPLIT.md — the one authoritative tuning / sealed / reserve split

Committed 2026-11-22, **before D0** and before any data member was downloaded or opened. The re-sealing rule below applies automatically.

## Sources (layout read from the zip central directories by HTTP range requests, 2026-11-22; nothing extracted)

- Zenodo record 13273331 v1.0.0 (2024-08-26, CC-BY-4.0), four zips totalling 112,527,420,393 B compressed.
- **R1** = `google_105Q_surface_code_d3_d5_d7.zip` (5,716,907,033 B compressed; 9,959 entries; 12,799,703,787 B
  uncompressed). 420 instances = `d{3,5,7}_at_<patch>/{X,Z}/r{01,10,13,30,50,…,250}`:
  d3: 9 patches × 2 bases × 15 r = 270; d5: 4 patches × 2 × 15 = 120; d7: 1 patch (`q6_7`) × 2 × 15 = 30.
- **R2** = `google_72Q_repetition_code_d29.zip` (65,033,044,069 B compressed; 2,406 entries). 200 samples:
  `Z/sample_00…99` and `X/sample_00…99`, each `detection_events.b8` = 350,700,000 B.

## Tuning data (everything Phase 0 touches; the only data used to fit, tune, choose b / threads / β, or repair)

- R1 **d = 3**, all 270 instances (both bases).
- R1 **d = 5**, all 120 instances (both bases).
- R1 **d = 7 Z-basis**, all 15 instances `d7_at_q6_7/Z/r*` (per instance and pooled).
- R2 — the **four Phase-0 samples**, drawn with `random.Random(20261122)`, 2 per basis:
  `Z/sample_64`, `Z/sample_72`, `X/sample_30`, `X/sample_80`.
- **S1** = Stim rotated surface-code memory (Z basis), SI1000 noise, d = 11, r = 11, K = 10^6, at both pinned
  physical error rates p ∈ {0.001, 0.002}; generation seeds 1101 (p = 0.001) and 1102 (p = 0.002).
- **S4** = Stim repetition-code memory, d = 43, r = 43, SI1000 noise p = 0.001, K = 10^6, seed 4301.

## Sealed data (never downloaded, opened or timed before the engine + cost model freeze; opened once per freeze)

- R1 **d = 7 X-basis**, all 15 instances `d7_at_q6_7/X/r*` (per instance and pooled).
- R2 — **16 samples**, drawn from the 196 not used in Phase 0 with `random.Random(20261123)`, 8 per basis:
  Z: `sample_11, 20, 22, 63, 73, 75, 85, 98`; X: `sample_03, 09, 23, 49, 50, 70, 85, 96`.
- **S2** = Stim rotated surface code, SI1000 p = 0.001, d = 15, r = 15, K = 10^6, seed 1501.
- **S3** = Stim rotated surface code, SI1000 p = 0.001, d = 21, r = 21, K = 10^6, seed 2101.
  (The one sensitivity cell at K = 10^7 is S2 with seed 1502.)

## Reserve (untouched; used only if the re-sealing rule fires)

- R2: `Z/sample_25`, `X/sample_95`, drawn from the remaining samples with `random.Random(20261124)`.
- Stim rotated surface code, SI1000 p = 0.001, d = 17, r = 17, K = 10^6, seed 1701 — **generated only after the new
  freeze**.

## Rules

1. A **cell** is (workload, dataset); a sealed cell uses only sealed data. The headline is reported on all cells and on
   the sealed cells alone, and H-a must hold on the sealed cells alone.
2. **Split guard.** Sealed members are stored under `~/data/sealed/` in the WSL distribution, results under
   `runs/sealed/`; `pql/split_guard.py` refuses to read either unless the frozen commit is recorded in
   `prereg/FREEZE.md`. Tuning data lives under `~/data/tuning/`.
3. **Re-sealing rule.** If a sealed result guides any change (kernel, model, budget, repair), those cells become tuning
   cells in the paper's bookkeeping, and the headline needs the reserve.
4. Phase 0 never downloads or opens sealed data (R1 d = 7 X-basis members, the 16 sealed R2 samples, S2, S3).
5. The R2 draw for the sealed set is fixed here, before any R2 timing.
6. The pinned physical error rates of S1–S4 and the reserve (0.001 and 0.002, SI1000) are a Phase-0 choice made before
   any data exists, and they were not changed.
