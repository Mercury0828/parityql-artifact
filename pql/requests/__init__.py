"""Native request generators (guide §P4.2). Each generator logs, per level, the native requests R_nat, the
rewritten requests R_rw (always empty here, checked) and the new requests after the scalar cache.

Interpretation notes (all from the sources, recorded in derisk/PREREG.md):
- Arms et al. Alg. 3 (arXiv 2512.10814v2, p. 12): for every hyperedge S of the incidence matrix M, sorted by
  decreasing cardinality, and for every B ⊆ S, the depolarization ω[B] is computed from the data unless B is already
  in the scalar map ω. B = ∅ has parity 0 on every shot; it is logged as a weight-0 request and not executed.
- Arms et al. Alg. 4 (p. 13): frontier F' of (k+1)-cliques of the significant-pair graph G; ψ_{S+} needs ω_B for all
  B ⊆ S; σ_S is the moment of Eq. (41) (an AND moment, native moments branch, not a parity request).
  The pseudocode line "D ← F' ∩ D" is read as D ← F' ∪ D (the intersection would empty D at the first level;
  Alg. 2 has the same line); recorded as an interpretation.
- Takou et al. App. B (arXiv 2606.11496v2): R_E multiplies m_A over all non-empty A ⊆ E for every support E of size
  ≤ 4 of the reference DEM; m_A is the polarization of mask A; the bootstrap resamples the shots 100 times.
- BK25 §4.2 (arXiv 2504.14643v1): level 1 all single bits, level 2 all pairs of non-excluded bits, level w the
  w-hypercliques of the level-(w-1) hypergraph of classes with nonzero aggregated attenuation; "nonzero" needs a
  significance test that BK25 does not specify; W4 uses Alg. 4's test (pre-registered).
"""
