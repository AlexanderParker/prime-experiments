# docs/novel/gear-cell-decomposition.md

## Objects

1. `H_5(1) = sum_g W_1(g) e(g/5)`: "the DFT of the machine's gap histogram at gear 5" (L11-12).
2. Exposed set `A_p` (`|A_p| = p-2`); "`p-2` consecutive exposed phases span exactly `p` slots" (L20-22).
3. Cell matrix `M[i][s]`: the `(p-2) x (p-2)` integer matrix indexed by "(start phase `i`, `n mod (p-2)`), where `n` = the number of exposed `p`-phases the gap crosses" (L24-28).
4. Mirror involution `k -> -k`, which "pairs cell `(i,s)` with `(-(phase_i + Delta), s)`" (L29).
5. Gear-5 tables: `A_5 = {0,2,3}`, `Delta[i][s] = [[0,2,3],[0,1,3],[0,2,4]]`, "`T[r][v]` = #gaps starting at slot residue `r` with length `v (mod 5)`" (L35-36).
6. The three integers `(e,b,c) = (T[2][0], T[0][2], T[0][3])`, `a = N/3 - b - c`, and the gap residue classes `N_r` (L41-45).
7. Pole bracket `B = H(1-omega)/omega` (L63); `D := (N_0+N_1) - (N_2+N_4)` (L71); `alpha_r = beta_r - beta_{-r}`, `beta_r = N_{r+1} - N_r` (L75-76).
8. Mean arm: `((2-phi)n_side^2 - N)/(N-1)`, the mean of `What_j(omega)` over all proper depths (L131-133).
9. Phase-blind step model: "`M[i][s]` independent of `i`" (L139).
10. Corridor-renewal ladder: "model the openings as an independent thinning, at the rate fixed by the true mean gap, of the slots exposed mod `m`, and compute `E[omega^gap]` exactly by first passage on the `m`-cycle" (L146-148).
11. Endpoint cell matrix: "`C[a][b] = #{ gaps with o = a, o' = b (mod p) }`, `a, b in A_p`" (L319).
12. Gap-length class asymmetries `alpha_v = N_v - N_{-v}` (round 28), stated to be "a different pair" from round 25's bracket asymmetries (L361-364).

## Laws, each with its status

1. "`zeta^{gap}` depends ONLY on the pair (start phase `i`, `n mod (p-2)`)" (L24-25). Document status: "PROVED (elementary, complete as written) + SCRIPT-VERIFIED (exact integers)" (L193).
2. "CRT fixes the row sums (`N/(p-2)` each, exactly)"; "`(p-2)^2` cells, `p-2` mirror-fixed, hence `(p-2)(p-1)/2` orbits and `(p-2)(p-3)/2` free integers after the row sums. At `p = 5` that is THREE." (L28-31).
3. Gear-5 mirror equalities "`T[0][2] = T[3][2]`, `T[0][3] = T[2][3]`, `T[2][0] = T[3][0]`"; `N_0 = a + 2e`, `N_1 = N/3 - e - c`, `N_2 = 2b`, `N_3 = 2c`, `N_4 = N/3 - e - b`; "`N_2` and `N_3` are always even" (L39-47).
4. "THE MIRROR RELATION. `2 (N_1 - N_4) = N_2 - N_3`, exactly, at every machine." (L49-50). Asserted "at m11/13/17/19 from full-period scans AND at m11/13/17/19/23/29/31 from the census histograms" (L196-198).
5. Three-integer closed form: "`Re H_5(1) = phi*N/3 + (3-phi)*e - ((3phi+1)/2)*(b+c)`; `Im H_5(1) = (2 sin36 + sin72) * (b - c)`" (L55-56).
6. THEOREM: "`D := (N_0+N_1) - (N_2+N_4)` is ODD at every machine; equivalently `(N_2+N_3) - 2 N_0 = 2 (mod 4)`. The pole phase `126 deg` is NEVER attained exactly, at any machine." (L71-73). Asserted at every full-period machine (L200-201); `spiral29.py` defects "38, 282, 2998, 37306, 634182, 13462586 - all `= 2 mod 4`" at m11..m29 (L206-208).
7. Round-26 correction: "the antipodal gap has length 1 at every machine, so `W_1(1)` is the ONLY odd entry of the gap histogram; hence for EVERY modulus `p`, `N_1^(p)` is odd and every other `N_r^(p)` is even, and alpha_1(p) = ... = ODD, so `B_p` is never exactly real. EVERY gear is parity-obstructed" (L102-110). Proved in `mirror-parity-laws.md` 7.3 (cited).
8. GF(2) table: p = 5: 9 cells, 6 orbits, 3 free, 2 pole equations, obstructed; p = 7: 25, 15, 10, 3, not; p = 11..37 not (L93-97); to be read as "cell-orbit-obstructed" (L113-114).
9. Measured ratio `alpha_1/alpha_2` at m11..m37 (exact ladder, round 27): "-0.863636, -0.839286, -0.730507, -0.640249, -0.644811, -0.623140, -0.594340, -0.577765 (-1/phi = -0.618034)" (L261-262); exact m37 row "`alpha_1 = 4,107,707,379`, `alpha_2 = -7,109,650,222`" (L258).
10. Gear 7 versus gear 5 (bracket normalisation), measured: "`max|alpha|/N` = 0.259 -> 0.168 over m11..m37, versus gear 5's 0.141 -> 0.019"; "`arg B(5,1)` converges to 0 while `arg B(7,1)` climbs `-2.4 -> +17.0`" (L122-124).
11. Exact anchor: "`sum_{j=1..N-1} What_j(omega) = (2-phi) n_side^2 - N`, real positive ... Verified over ALL `N-1` depths, exactly and real, at m11 and m13" (L130-135).
12. Phase grading, measured: "`N_2/2N_1` = 1.200, 1.126, 1.100, 1.081, 1.072, 1.065 and `N_3/2N_4` = 1.833, 1.344, 1.239, 1.177, 1.146, 1.126 at m11..m29, and the blind model recovers `|H|` to 91.5%, 93.5%, 94.5%, 95.2%, 95.5%, 95.7%" (L140-143).
13. Corridor-renewal ladder table, y = 11..29, columns m = 5 to 85085 (L152-159); gate "at `m = P` the model reproduces the machine to `1e-9` (asserted)" (L149). "NO fixed corridor depth reproduces the flat 1.015." (L161).
14. Amplitude `|H_5(1)|/N * lam` at m11..m37, exact: "1.125953, 1.036230, 1.015003, 1.013946, 1.019315, 1.016081, 1.009970, 1.014085"; "OSCILLATES inside `[1.0100, 1.0193]` from `m17` on" (L283-289).
15. Round-27 cross-gates: "the total gap count equals `prod (q-2)` and the gap sum equals `P` at all eight machines; gap 1 is the ONLY odd histogram entry at all eight ...; `alpha_1` is odd at all eight" (L296-299).
16. Round 28, endpoint mirror law: "`C[a][b] = C[-b][-a]` exactly, at every machine (asserted cell for cell at m11..m23 for both gears)"; row and column sums "exactly `N/(p-2)` by CRT" (L321-326). Status: "SCRIPT-VERIFIED, exact, m11..m23, gears 5 and 7" (L305).
17. Round 28, leading orbit (deviation from `N/(p-2)^2` as a fraction of `N`): gear 5 `(0,2)` at +0.1111, +0.0869, +0.0759, +0.0684, +0.0631 (m11..m23); gear 7 `(0,2)` +0.0637 (m11), `(0,2)` +0.0448 (m13), `(0,0)fix` -0.0371 (m17), `(4,3)fix` -0.0337 (m19), `(4,3)fix` -0.0323 (m23) (L336-339).
18. Round 28 cross-check: gear 5's gap-length class asymmetries "`alpha_2 = 2 * alpha_1` EXACTLY at all five machines (`19/38`, `165/330`, `2199/4398`, `34069/68138`, `656539/1313078`)" (L353-355).
19. Endpoint normalisation: "`max|alpha|/N` decays `0.2815 -> 0.1651` at gear 5 and `0.2519 -> 0.0715` at gear 7" (L364-366).

## Regularities whose mechanism is open

1. The amplitude plateau: "OSCILLATES inside `[1.0100, 1.0193]` from `m17` on, with no monotone trend ... Neither model's asymptotic direction is confirmed by the data; what is established is that the quantity is not settling and not breaking, at least to `m37`." (L288-294). Round 25 called the flatness "the cancellation of those two drifts" (L162-164); round 27's m31 -> m37 move went against one model and against prediction P8 (L289-292).
2. The ratio ladder `alpha_1/alpha_2`: monotone from -0.864 to -0.578, passing through `-1/phi`; "the convergence itself is measured, not derived" (L234-235); round 27: "The apparent golden limit was a coincidence" (L274-275). mechanism: open for the ladder.
3. Gear 7's leading orbit "MIGRATES, AND FROM m17 ON IT SITS ON A MIRROR-FIXED CELL" (L341-342); gear 5's is stable. mechanism: open for the migration.
4. "Gear 7's three asymmetries are in no fixed ratio and REORDER (`alpha_2` largest at m11..m17, `alpha_3` at m19..m23)" (L357-358).
5. "`arg B(7,1)` climbs `-2.4 -> +17.0`" (L124). Measured only.
6. The phase-graded part of the amplitude "is SHRINKING" (L144-145): ~8.5% to ~4.3% over m11..m29. Measured only.

## Construction arguments

1. The cell decomposition: "Openings avoid `p`'s two teeth, so they lie on the exposed set `A_p` (`|A_p| = p-2`), and `p-2` consecutive exposed phases span exactly `p` slots. Hence ... `zeta^{gap}` depends ONLY on the pair (start phase `i`, `n mod (p-2)`)" (L20-25). Completed.
2. "CRT fixes the row sums ..., and the mirror involution `k -> -k` pairs cell `(i,s)` with `(-(phase_i + Delta), s)`", leaving `(p-2)(p-3)/2` free integers (L28-31). Completed.
3. The parity theorem: "(b) reads `2 (b + c - e) = N/3`. But `N = prod (q-2)` is a product of odd numbers, so `N/3` is ODD and (b) is unsatisfiable" (L68-69); "the two sines are `Q`-independent, so realness with integer `alpha` forces `alpha_1 = alpha_2 = 0`, while `alpha_1 = -D` is odd" (L77-78). Completed. Scope line L85-87: "the parity floor forces the deviation to be nonzero but only by `~1e-6` degrees".
4. Every gear: "the antipodal gap has length 1 at every machine, so `W_1(1)` is the ONLY odd entry of the gap histogram; hence for EVERY modulus `p` ... `B_p` is never exactly real" (L103-109). Completed.
5. "What the machine does instead is drive the RATIO to the irrational golden direction" (L78-79).
6. Codimension: "at `p = 5` realness is ONE ratio of two integers approaching one irrational direction; at `p = 7` THREE independent asymmetries must vanish at once" (L119-121). Stated as the structural asymmetry.
7. Endpoint mirror: "the mirror `k -> -k` sends the gap `(o, o')` to `(-o', -o)`, so `C[a][b] = C[-b][-a]` exactly" (L321-324). Completed.
8. Round-28 reading: "the mirror constrains PAIRED orbits ... and says NOTHING about the anti-diagonal. A drift that has migrated onto fixed cells is precisely a drift the parity argument cannot reach." (L344-348).

## Open leads

1. U7: "its 'why so much slower' half is answered only in the endpoint normalisation, and remains open in the bracket normalisation it was originally asked in" (L369-371); round 25's "gear 7's asymmetries decay far more slowly" "was NOT reproduced here" (L367-368).
2. The amplitude: "not settling and not breaking, at least to `m37`" (L293-294).
3. The ratio ladder after the crossing: increments "decaying, but the ladder is not turning round" (L267-268); no limit is identified ("no golden limit is in evidence", L280).
5. "Not yet checked (no web access in this lane). Suggested terms: ..." (L241-247).
6. "The census-file defect found by the parity law (missing wrap gap in every full-period `ghist` row) is a process finding for the whole team." (L224-225).
7. "the free-integer count `(p-2)(p-3)/2` is another 'arity' that grows with the gear" (L232-233). Not taken further.
8. Round 28 covers m11..m23 only (L305).
9. Why gear 7's drift moves onto mirror-fixed cells: not addressed (L341-349).
