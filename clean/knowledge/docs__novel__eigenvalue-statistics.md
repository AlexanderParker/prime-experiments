# docs/novel/eigenvalue-statistics.md

## Objects

1. The slot shift `S_P` ("a single P-cycle") and the renewal operator `R` (Constructor R35), "a single |E|-cycle permutation" (L24-26).
2. The circulant `C_M` "(symmetric, integer; matrix-formulation piece 7)": "eigenvalues lambda(j_5..j_y) = prod_q h_q(j_q), h_q(0) = q-2, h_q(j) = -2cos(2 pi j u_q/q)" (L28-30).
3. Desymmetrized spectrum: "one representative per mirror class, size prod (q+1)/2" (L36-37).
4. `<r~>`: "consecutive-spacing-ratio statistic" with reference values "Poisson 0.38629, GOE 0.53590, GUE 0.60266, clock 1.0" (L37-38).
6. Per-gear factor set `S_q = {q-2} u {-2 cos(2 pi r / q) : r = 1..q-1}` (L139-140).
7. The per-gear sign group: the degeneracy group "exactly (Z/2)^{#gears}" (L151-152, L177-178).

## Laws, each with its status

1. "UNITARIES = CLOCKS (exact, no numerics): ... eigenphases are ALL n-th roots of unity, exactly equidistributed: spacing distribution delta(s-1), spacing ratio r = 1" (L24-27). Status: "Clock spectra: PROVED (permutation cycle structure)" (L83).
2. Mirror-degeneracy law: "the number of tied consecutive pairs in the full sorted spectrum equals P - prod_q (q+1)/2, EXACTLY, at machines 11/13/17 (313, 4501, 80549)" (L32-35). Round 21: "exact integer counts, asserted (11/13/17)" (L83-84). Round 27: "THEOREM (no accidental collisions, at any machine)": "lambda(j) = lambda(j') iff j'_q = +-j_q at every gear ... #distinct = prod (q+1)/2 and the tie count is P - prod (q+1)/2, AT EVERY MACHINE" (L138-155). Proved in the text (cyclotomic linear-disjointness argument, L142-150); no kernel name.
3. `<r~>` of the desymmetrized spectrum at machines 11..31: 0.3964, 0.3867, 0.3963, 0.3945, 0.3871, 0.3865, 0.3862 with levels 72 to 1.31e8 (L40-42); "Machine 31 (130,636,800 exact levels) sits at 0.3862 - Poisson to four figures" (L44-45). Float statistics on closed-form eigenvalues (L84-85).
4. "KS distance of the unfolded nearest-neighbour spacings to Poisson e^{-s}: 0.43 -> 0.0022 (m29) -> 0.039 (m31 ...); KS to the GOE Wigner surmise stays 0.19-0.59 throughout. Repulsion probe P(s < 0.1): 0.0940 at m29/31 vs Poisson 0.0952, GOE 0.0078" (L45-49).
5. "Near-collisions inside the desymmetrized list at 1e-12 relative tolerance: 0, 0, 0, 0, 0, 6, 613 (m11..31)" (L50-52).
6. "Determinant trivia (exact): prod_{k=1}^{q-1} (-2cos(2 pi k/q)) = 1 for odd q, hence det C_M = prod (q-2) = the open count." (L53-54).
7. "Pre-registered expectation (Poisson, written in the script docstring before running) CONFIRMED." (L87-88).
8. Round-22 continuation: the non-tensor sector's Hermitian operators "are disjoint unions of path graphs (one per gap), so their spectra have only O(F^2) distinct levels with P/F^2-fold ties and Farey/Hall spacings with a hard gap - <r~> = 0.703, ABOVE GUE; and the operators that carry the sector's growing Kronecker rank ... are nilpotent, spectrum {0}"; "clock 1.000 > Farey-Chebyshev 0.703 > GUE 0.603 > GOE 0.536 > Poisson 0.386" (L100-108).
9. Round 27, m29 near-collisions: "finds exactly those 6 pairs within 1e-12, and recomputes each pair at 60 decimal digits with mpmath. All six separate; the smallest 60-digit separation is 8.635e-14" (L158-161); "the median adjacent spacing of the desymmetrized spectrum is 1.30e-05, the bottom 1% of spacings are below 4.20e-08, and 19.0% of levels sit inside |lambda| < 1" (L162-164).
10. Round 27 gates: "Part A independently re-derives round 21's tie counts 313 / 4501 / 80549 at m11/13/17 by brute force over the full spectrum" (L170-172).

## Regularities whose mechanism is open

1. KS distance to Poisson is not monotone: "0.43 -> 0.0022 (m29) -> 0.039 (m31; the residual is unfolding-sensitive near the density singularity at 0)" (L45-47). One-clause account, not tested.
2. "19.0% of levels sit inside |lambda| < 1" (L164): the crowding is measured; no formula for it is given.

## Construction arguments

1. "The mirror symmetry k -> -k makes every nonzero local frequency doubly degenerate, so the full spectrum carries systematic 2^m-fold degeneracies." (L30-32). Completed; upgraded to "THE DEGENERACY IS EXACTLY THE PER-GEAR SIGN GROUP" (L151-152).
2. "GUE requires level repulsion, i.e. coupling between the gear factors, and any operator whose spectrum is a CRT product multiset is in the integrable/Berry-Tabor class (Poisson) by construction" (L59-62). Then: "a Hilbert-Polya-like object for the machine, if one exists, must live on the NON-tensor sector - the same B = I - (x)E_q obstruction ... that blocks per-gear factorisation of F is exactly what a GUE-bearing operator would need to couple. The two failures are one failure." (L62-67). The line
3. No accidental collisions (L138-155): per-gear factors lie in real cyclotomic fields `K_q` of pairwise coprime conductor, "so each K_q is linearly disjoint from the compositum of the others and meets it in Q; hence every a_q lies in Q. And a_q in Q forces f_q = f'_q". Completed.
4. "Its Hermitian operators are disjoint unions of path graphs (one per gap), so their spectra have only O(F^2) distinct levels with P/F^2-fold ties" (L102-104). Completed (in the companion entry).
---

## The owner's words

1. "Established round 21 (Lateral; the human's Riemann-bridge test, stated 2026-08-24)." (L5-6). The human's wording is not quoted; the document states the question as "do Jacobsthal-type operators drift toward GUE as machines grow?" (L15-17).

## Open leads

1. "Not yet checked (agent without web access). Terms for the manager: ..." (L121-127).
2. "m31's 613 are covered by the theorem (they cannot be exact) and were not re-measured - holding 1.3e8 labelled levels is not memory-safe in this implementation" (L164-167).
3. The m31 KS residual 0.039, "unfolding-sensitive near the density singularity at 0" (L46-47); nothing later picks it up.
4. The degeneracy theorem is proved in prose (L138-155); no Lean statement is mentioned.
