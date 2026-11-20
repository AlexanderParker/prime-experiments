# research/proof/manager_notes.md

## Objects

1. The budget inequality per step, decomposed on the top gear's two arcs (L6-12): "With a = 2 round(q'/6) (the short arc) and b = q' - a (the long arc), a + b = q'"; "F(M+q') - F(M) = [F_2(M) - F(M)] + [F(M+q') - F_2(M)]", labelled "join cost" and "extra-kill cost".
2. Budget slack per step (L14): "b - join cost".
3. One-class world (L18-20): "Ordinary Jacobsthal on primorials P_k (one killed residue per prime), full periods to P_9", with the columns j, one-hole, two-hole.
4. Sole-coverer profile (L43-47): for each gear, the columns of a record stretch that it alone covers.
5. Hole costs (L56-57): "F_{J+1} - F_J at a fixed machine".
6. Phase-shift translate (L61-63): "For a prime q0 | P choose t = 0 mod P/q0, t = -x mod q0. The translate by t covers x and uncovers exactly the columns that q0 alone covered."

## Laws, each with its status

1. The decomposition (L10-12): join cost "(measured 2..16)"; extra-kill cost "(<= a at literal steps, kernel at six; 20 vs 12 once, padded)".
2. Budget slack "measured 5, 6, 6, 9, 14, 9, 15, 25, 17, 18, 19, 25 at 11->13 .. 53->59" (L14-15); window growth "(q'^2 - p^2)/6 = 8, 20, 12, 28, 52, 20, 68, 52, 28, 60, 100, 112 at the same steps" (L15-16); "Typical gap (period / openings) 2.85 .. 6.8" (L16).
3. "one-hole(P_k) = j(P_{k+1}) and two-hole(P_k) = j(P_{k+2}) at every k shown" (L33), k = 1 to 9, full periods; reason given at L33-36.
4. "through k = 18, the pair statement is exactly the increment statement j(P_{k+1}) <= j(P_k) + p_{k+1}, which Hagedorn's values satisfy" (L36-38); the condition j(P_k) < 2 p_{k+1} holds "through k = 18 (first failure k = 19: 152 >= 2 x 71)" (L35-36).
5. Sole coverers (L45-48), "exact, full periods": "In every record stretch and every one-hole record stretch, one-class P_5..P_8 and two-class m11..m19, EVERY gear is the sole coverer of at least one column ... and the top gear is the sole coverer of exactly 1 or 2 columns."
6. Overlap (L48-49): "columns struck by two or more gears are 3/13, 5/21, 7/25, 12/33 (one-class P_5..P_8) and 1/6, 1/10, 3/17, 6/24 (two-class m11..m19)".
7. Removing the top gear (L53-55): "F(M) <= F_2(M^-)" (when the top gear is sole at one column) and "F_2(M) <= F_3(M^-) or F_4(M^-)".
8. Phase-shift lemma (L59-66), "one-class, elementary": "in a one-hole RECORD stretch every prime is the sole coverer of at least one column"; "The q0-only columns are multiples of q0, so at most (g1 + g2)/q0 + 1 of them, spaced >= q0 apart."

## Regularities whose mechanism is open

1. The budget slack is "widening" over 11->13 to 53->59 (L14-15).
2. "the top gear is the sole coverer of exactly 1 or 2 columns" (L47-48); the "no idle gear" half has a reason (L46-47), the "1 or 2" does not.
3. "a record stretch is a near-perfect tiling" (L49-50): overlaps 3/13 to 12/33 and 1/6 to 6/24.
4. Hagedorn's increments "2,2,4,4,8,4,8,6,6,12,8,8,16,10,6,12,14,20,22,... against primes 3,5,7,..." (L38).
5. Hole costs "not monotone in J (m29: 12, 10, 5, 15, 5)" (L57).

## Construction arguments

1. One-hole equals next record (L33-36): "gaps between coprimes are even, so two kills by one new prime p in a stretch need a gap that is a positive multiple of p, hence >= 2p, impossible while j(P_k) < 2 p_{k+1}".
2. Two-class chains (L40-41): "The two-class machine has chains from the start (letters a ~ q'/3 < F)".
3. No idle gear (L46-47): "a phase shift of an idle gear would cover the hole and lengthen the record".
4. Removing the top gear (L53-56): "removing the top gear turns the record stretch of M into a one-hole stretch of M-minus-top".
5. Phase shift (L61-65): "else the translate is a full cover longer than j, contradiction".

## Open leads

1. L12: the extra-kill cost "20 vs 12 once, padded".
2. L40-41: "The two-class machine has chains from the start (letters a ~ q'/3 < F), which is why its ladder is harder than the one-class ladder at the same size."
3. L53: "Consequence tried, not closed".
4. L67-68: "it is the only mechanism found so far that moves a hole, and it says the hole cost is governed by how few columns the top primes cover alone."
