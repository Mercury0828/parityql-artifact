# Method versions, pilots and the repetition-target calibration (§5.2 of the paper)

All numbers below come from the result files in `derisk/results/`; the paper's §5.2 summarises them.

## Method versions run on the 76 cells (Table "main" of the paper)
| Version | Result files | Notes |
|---|---|---|
| v16 | `M2/timed_ha1.json`, `M2/timed_ha1b.json` | More than 5% slower than B2 on two originally sealed W1 cells (S3 W1 0.917, one R2 sample 0.951). The W1 stages of the two pooled R1 cells exceeded the host-load limit after their 5 GB data set was loaded, also in their one re-run (37–40%); the table uses the re-run values (1.17 tuning, 1.29 originally sealed; main pass 1.16 and 1.25). The settle rule was introduced only with v19. |
| v19 | `M2/timed_hav19a.json`, `M2/timed_hav19ar.json`, `M2/timed_hav19b.json` | Removed both losses; 0.904 on the tuning cell S4 W1 (a 6 ms batch, at most 61 repetitions per series, about 0.4 s of timed execution). |
| v20 | `M2/timed_hav20a.json`, `M2/timed_hav20b.json` | Final version (12-second repetition target). |

## Pilots on tuning cells (adoption rule: geometric mean ≥ 1.5, high-order geometric mean ≥ 2.0, every gain ≥ 1/1.05; from P5′ on, no cell with q = T_v16 / T_candidate < 0.97 whose interval upper end is also below 0.97, v16 timed in the same session; P6 and P7 first required a matched-layout overhead ≤ 3% at both layouts on S4 W1)
| Pilot | Version | Cells | geo | high-order geo | min | Outcome | Result files |
|---|---|---|---|---|---|---|---|
| P5 | v17 | 18 | 2.33 | 2.21 | 0.914 | not adopted | `M1/timed_t8p5.json` |
| P5′ | v18 | 18 | 2.50 | 2.86 | 0.876 | not adopted | `M1/timed_t8p5b.json` |
| P5″ | v19 | 18 | 2.44 | 2.94 | 0.985 | adopted | `M1/timed_t8p5d.json`, `M1/timed_t8p5e.json` (re-run of a void stage) |
| P6 | v20 | S4 W1 | matched layout 1.096 (limit 1.03) | | | stopped | `M2/timed_p6s1a.json`, `M2/timed_p6s1b.json` |
| P7 | v20 | 26 | 2.25 | 2.05 | 0.995 | adopted | `M2/timed_p7s1a.json`, `M2/timed_p7s1b.json`, `M2/timed_p7s2.json` |

## Repetition-target calibration (after P6)
Repeated runs of the P6 comparison within one hour gave 0.957 to 1.090, and two identical B2 runs differed by up to 3%.
Standard deviation of the log ratio over 8 runs: 0.0145 at 4 s per series (above the bound 0.0127 set in advance) and
0.0118 at 12 s (one-sided 95% upper limit 0.0211), an engineering estimate rather than a test. The full procedure on
S4 W1 gave 0.985 at 4 s and 1.115 at 12 s, with B2's pre-pass choosing a different order in the second run.
Files: `M2/cal12_t4{a,b}.json`, `M2/cal12_t12{a,b}.json`, `M2/cal12_t{4,12}_eval.txt`, `M2/timed_cal12f{4,12}.json`
(evaluation: `tools/m2_cal12_eval.py`).

## Not part of the paper's comparisons
The original fixed-route (H-b) campaign on the i9 did not complete S3 W4: its run of the fixed-route driver stopped on
a malformed line ending in the item list (`hb20_items.txt` lists 48 items; 47 have i9 results). S3 W4 was later run on
the server (`hb_hb20s3c.json`, see the README) and is reported apart from the i9 cells.
