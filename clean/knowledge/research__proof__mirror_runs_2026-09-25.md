# research/proof/mirror_runs_2026-09-25.md

## Objects

- a1. `P (j) := Nat.minFac (900*j^2 - 1)` (line 8); `P_eq_minFac_legs`: P j = minFac((30j-1)(30j+1)) (line 9).
- a2. `StrikesCopy g k := g ∣ (30k-1)(30k+1)` (line 29).
- a3. `TwinNode p := p.Prime ∧ (p+2).Prime` (line 51).
- a4. `NextNode s t := TwinNode t ∧ s < t ∧ no TwinNode strictly between` (line 52).
- a5. `Rung s r := TwinNode r ∧ s < r ∧ r+2 ≤ s#` (line 53).
- a6. `Good s := ∃ t, NextNode s t ∧ t+2 ≤ s#` (line 54).
- a7. `RangeAll := ∀ q ≥ 7, RangeStatement q` (line 55).
- a8. `GoodReach`: "an inductive with root 29 that steps s → s⁺ only when s⁺+2 ≤ s#" (line 56).
- a9. `NS := every good node s ≥ 29 has s⁺ and s⁺⁺ with s⁺⁺+2 ≤ s#` (line 57); `NSAll := the same for every node s ≥ 29, with no goodness condition` (line 58).
- a10. Notation: "M = q#/30, a = q#/2, ρ = a+1" (line 93).
- a11. Mirror pair: "The pair is P_d = {s, M-s} with s = (M-d)/2 and d odd in [1, M-2]" (line 93).
- a12. Legs: "Low legs are L1 = a-15d-1 and L2 = a-15d+1; high legs are H1 = a+15d-1 and H2 = a+15d+1" (line 93).
- a13. "t_g = 15⁻¹ mod g and w_g = (ρ-g²)/15" (line 93).
- a14. "U⁻ = {g ∈ U_q : g² ≤ ρ}. Q = the largest prime ≤ √ρ" (line 93).
- a15. "DD_q = Del ∩ (-Del) and D(h,g) = -D(g,h)" (line 114) (doubly deleted set; Del not defined in this document).
- a16. R: "an order-reversing involution of [0, √(2ρ)]" mapping (√(ρ-15d), √(2ρ)] onto [0, √(ρ+15d)) and [0, √(ρ-15d)] onto [√(ρ+15d), √(2ρ)] (line 136).
- a17. G(low), G(high) (line 138) and A(low), A(high) (lines 168-171): gear sets acting on / deleting the low and high member; used, no separate definition line in this document.
- a18. "Loss_q = revealed low survivors with lower leg ≤ √ρ (twins with legs in (q, √ρ])" (line 149).
- a19. "Gain_q = high survivors in S_Q with a leg h·h', √ρ < h ≤ h' prime" (line 150).
- a20. Core: "the core d ≤ R, with R = min((ρ - g₋²)/15, the largest d with 15d < g₊² - ρ)" (line 199); g₋ / g₊ tabulated at line 200.
- a21. d*: values "d* = 3, 5, 5, 5, 11, 11 at q = 7..23" (line 201); P_{d*} (line 204). Not defined in this document.
- a22. "F(d) = L1·L2·H1·H2 = ((a-15d)²-1)((a+15d)²-1) = (a²-(15d+1)²)(a²-(15d-1)²)" (line 215); root classes "±t(a-1) and ±t(a+1)" (line 216).
- a23. 3-class gear: "There are 4 distinct classes iff g ∤ (q#-2)(q#+2). Otherwise the classes are {0, ±2t}, with 0 a double root" (line 217).
- a24. Blocked D: "D is blocked at q when D(225D²-1) is q-smooth" (line 247).
- a25. "c_g(L) = 2⌊L/g⌋ + min(L mod g, 1) + [L mod g > σ_g] is the largest number of g-teeth in L consecutive copies" (line 261).
- a26. "τ_g(N) = ⌊(N-1)/2⌋·g + [N even]·σ_g is the smallest span of N teeth" (line 263).
- a27. Γ_q(n): used at lines 261-271 (values at B3); not defined in this document. q⁺ used at line 261-262, not defined here.
- a28. σ_g: tooth offset; "Tooth law σ = (κg±1)/15" (line 358).
- a29. "h_g = ⌈(g²-1)/30⌉" acting threshold (line 325).
- a30. B_1(q), B_2(37) (lines 297, 338): used, not defined in this document.

## Laws, each with its status

Kernel (PART 1; "none committed", line 1; "All three files are untracked", line 3):
- b1. RangeRegion `revealed_iff_minFac (hj : 1 ≤ j)`: ((30j-1).Prime ∧ (30j+1).Prime) ↔ 30j+1 < (P j)^2 (line 11). Build succeeded 3019 jobs, 0 errors, 0 warnings, no sorry (lines 18-19).
- b2. RangeRegion `blamed_iff_minFac`: negated form of (a) (line 12).
- b3. RangeRegion `total_blame_iff (Nmax)`: (¬∃ j, 1 ≤ j < Nmax with both legs prime) ↔ ∀ j with 1 ≤ j < Nmax, (P j)^2 ≤ 30j+1 (line 13).
- b4. RangeRegion `total_blame_iff_primorial (q)`: (b) at Nmax = primorial q / 30 (line 14). Reviewer flag: "true but says nothing" (line 21).
- b5. RangeRegion `minFac_sq_le_of_composite_dvd` (line 10).
- b6. RangeCentre `strikesCopy_iff_sq`: StrikesCopy g k ↔ g ∣ 900k^2 - 1, every k (line 30); `strikesCopy_iff_zmod (1 ≤ k)` (line 31).
- b7. RangeCentre `centre_law_field`: over any field with 30 ≠ 0 and 4 ≠ 0, both strike ↔ (b-a = 0 ∧ 900a^2-1 = 0) ∨ (a+b = 0 ∧ 225(b-a)^2-1 = 0) (line 32).
- b8. RangeCentre `centre_law (g.Prime, 7 ≤ g, 1 ≤ x, x < y)`: (StrikesCopy g x ∧ StrikesCopy g y) ↔ (g ∣ y-x ∧ g ∣ 900x^2-1) ∨ (g ∣ x+y ∧ g ∣ 225(y-x)^2-1) (line 33). Build success 3010 jobs, no sorry (lines 37-38).
- b9. RangeReach (38 theorems, 0 sorries, line 59; build success 3020 jobs, line 72): `range_iff_all_good`: RangeAll ↔ ∀ TwinNode s ≥ 29, Good s (line 60); `rangePrime_iff_all_good` (line 61); `good_iff_rangeStatement`: Good s ↔ RangeStatement s (line 62); `good_iff_exists_rung` (line 63).
- b10. RangeReach `goodReach_iff` and `GoodReach.initial`: "the reachable nodes are exactly an initial run of nodes from 29" (line 64); `reach_unbounded_iff` and `range_iff_reach_unbounded`: RangeAll ↔ GoodReach is unbounded (line 65).
- b11. RangeReach `ns_of_nsAll, all_good_of_ns, range_of_ns, rangePrime_of_ns, twins_unbounded_of_ns` (line 66); `ns_iff_two_rungs`: NS ↔ every node ≥ 29 has two distinct rungs (line 67); `ns_iff_no_single_rung` (line 68); `drop_at_most_one, first_bad, bad_iff_terminal` (line 69).
- b12. RangeReach `not_parent_unique`: "149 is a rung of both 29 and 59" (line 70); successor and rung lemmas `nextNode_unique, nextNode_le, exists_nextNode, exists_prevNode, rung_transport, overlap_agree, rungs_initial, rung_ge_next` (line 71). Maths A (mirror pairs under acting):
- b13. A1 "Class form, PROVED": prime g > q strikes the low member iff d ≡ M ± t_g (mod g), the high member iff d ≡ -M ± t_g; both members survivors or neither, survivors iff gcd(225d²-1, M) = 1 (lines 99-101). Checks: q = 7..19 all gears all odd d; q = 23, 169 gears against 3,718,214 odd d, 0 mismatches; survivor formula q = 7..23, 0 mismatches (lines 102-104).
- b14. A2 "Acting windows, PROVED": low member deleted iff some upper g in a low class has 15d ≤ ρ - g²; high member deleted iff some upper h in a high class has 15d ≥ h² - ρ; joint acting forces g² + h² < q#+2, hence gh < ρ; g = h only when g ∣ q#∓2, d ≡ 0 (mod g), same leg type, g ≤ √ρ (lines 106-110). Checks q = 7..23, 0 low and 0 high mismatches (line 111).
- b15. A3 "Involution, stands": DD_q = Del ∩ (-Del), D(h,g) = -D(g,h) (lines 113-114).
- b16. A4 "Leg classes, PROVED": leg classes in 15d-space a-1, a+1, 1-a, -1-a; two legs struck together only if g ∣ q#∓2, only at d ≡ 0 (mod g), same leg type; when g ∣ q#∓1 the four classes form the progression -3/2, -1/2, 1/2, 3/2 (lines 123-126).
- b17. A5 "5', PROVED": R order-reversing involution; g acts on the high member iff g² < ρ+15d, or g² = ρ+15d = 30(M-s)+1; sandwich G(low) ⊆ U⁻ ⊆ G(high) (lines 135-138).
- b18. A6 "Mean-height identity, PROVED; definitions corrected": Revealed_q = Loss_q ∪ (S_Q ∩ [1, M-1] \ Gain_q); low rule; high rule; composite legs of high S_Q copies are h·h' with √ρ < h < √(2ρ) and h' < 2√ρ; consequence "not-Range(q) ⟺ Loss_q = ∅ and S_q \ Strike(U⁻) ⊆ Gain_q" (lines 147-154). Series q = 7..23 "measurement only" (lines 157-165).
- b19. A8 "8', PROVED": for a survivor pair with gap d and prime g > q, g strikes both members iff g ∣ (q#-2)(q#+2) and g ∣ d; g acts on both iff 15d ≤ ρ - g² (lines 176-182).
- b20. A8 "Empty band (PROVED)": [1, w_g] contains no multiple of g iff q#/2 ∓ 1 = g(g+e) with e odd and 1 ≤ e ≤ 13, equivalently iff 2q# ∓ 4 + e² is a square (line 183).
- b21. A8 "Sole-striker set ⊆ primes of (q#∓2) in U⁻ (PROVED). Equality is measured at q = 13..23. It is strict at q = 11 (17)" (line 188).
- b22. A9 "Core, stands": machine prime p strikes pair d iff 15d ≡ ±1 (mod p); d = 1 lies in a tooth iff p ∣ 224, i.e. p = 7; on the core G(low) = G(high) = U⁻ (lines 197-199).
- b23. A11 "11', PROVED": root classes ±t(a-1), ±t(a+1), palindromic under d → -d which swaps low and high; 4 distinct classes iff g ∤ (q#-2)(q#+2), otherwise {0, ±2t} (lines 214-217). Maths B (run laws for upper gears on survivors):
- b24. B1 "Distance law, PROVED from the centre law": if a prime g ≥ 7 strikes x and x+D, then g ∣ D(15D-1)(15D+1); D = 1 always blocked (lines 245-247). Blocked D ≤ 120 table q = 23..47 (lines 250-257). Re-check: 1290 struck pairs, 0 violations (line 356).
- b25. B2 "PROVED": (a) triple law; (b) c_g(L) formula and n ≤ Σ c_{g_j}(W+1) ≤ 2k⌈(W+1)/q⁺⌉; (c) if Γ_q(2k+1) < q⁺ no k upper gears strike 2k+1 consecutive survivors; (d) τ_g(N) (lines 259-263). "(a), c_g and τ_g are exact residue laws. The bounds in (b) and (c) are budget inequalities" (line 264).
- b26. B3 "Exact values": Γ_q(5) = 10, 13, 19, 28, 36, 41, 47 at q = 11..31; Γ_37(2..5) = 39, 44, 52, 60 (DFS); Γ_41(2) = 50; Γ_29(9..12) = 54, 59, 63, 67; Γ_31(9..12) = 67, 69, 74, 78 (lines 266-271).
- b27. B4 "Measured, exhaustive": at q = 11..31 no two upper gears strike 5 consecutive survivors, mechanism listed per q (lines 273-280).
- b28. B6: no one-gear 3-run at q = 11..31; at q = 37 exactly one copy in [1, M-1] starts a one-gear 3-run; no one-gear 4-run at q = 37 (lines 299-305).
- b29. B8 "Alignment lemma, PROVED by a counting argument": at least ⌊R/G⌋ - 2n(k+1) - 2 values of v give copies whose survivors in the window are exactly s+K (lines 313-314). Flagged test: 69 cases at q = 29, 31, 0 violations, minimum slack 3 (line 316).
- b30. B9 "Acting pair law, exact, PROVED": for prime g ≥ 7, j ≥ 1, 0 < D < g: g strikes and acts on both j and j+D iff D ∈ {σ_g, g-σ_g}, g ∣ 2j+D, and 30j+1 ≥ g²; leg form (lines 318-320). Re-check: 6,264,960 triples, 0 mismatches (line 360).
- b31. B10 "PROVED": (a) acting is monotone from h_g = ⌈(g²-1)/30⌉ upward; (c) n ≤ Σ c_{g_j}(s_n - max(s_1, h_{g_j}) + 1), "budget-type"; alignment copies with v ≥ 1 lie at height ≥ M / ∏r_i (lines 324-328).
- b32. Tooth law σ = (κg±1)/15 for primes up to 20000: 0 violations (line 358); c_g and τ_g formulas: 0 mismatches (line 359).

## Regularities whose mechanism is open

- c1. A8 existence clause: "every such prime in U⁻ has a survivor multiple in its band ... holds at q = 11..79" (line 186; re-check line 354). Measured; mechanism: open.
- c2. A8: "For q ≤ 3000, the only square is at q = 7 (q#-2, e = 5, g = 8), and 8 is not prime" (line 185; re-check line 354). Measured.
- c3. A8: sole-striker set equals primes of (q#∓2) in U⁻ "measured at q = 13..23", strict at q = 11 (line 188). Only the inclusion is proved.
- c4. A8: acting-both sets at q = 11..23 "each equal to the primes of (q#∓2) in U⁻, with every such d ≡ 0 (mod g)" (line 187).
- c5. A9: "d* lies in the core at q = 11..23" (line 201); "measured only at q = 11..23" (line 235).
- c6. A7: pairs whose high member is deleted only by a gear above √ρ "exist at q = 13, 17, 19, 23 and not at q = 7, 11" (line 173); re-run count without the "low also deleted" condition "0, 2, 14, 73, 882, 11133, which equals |Gain ∩ S_Q|" (line 174). Stated as an equality of series; no argument on the line.
- c7. B3: "The inner and cyclic values agree" for Γ_q(5) at q = 11..31 (line 267).
- c8. B4: at q = 29 and q = 31, in the aligned 5-runs not removed by a blocked D "no upper h completes the run" (lines 278-279). Stated as observed in the exhaustive scan.
- c9. B6: "No one-gear 3-run exists at q = 11..31" and at q = 37 "exactly one copy in [1, M-1]" (lines 300-301); "exactly one class is aligned" (line 303); "The two g = 43 classes are a mirror pair: 224657416074 + 22700521710 + 43 = M" (line 304).
- c10. B10(d): "Every instance above has every strike acting. The lowest instance is at 2749631283" (line 327).

## Construction arguments

- g1. Kernel reach: "the reachable nodes are exactly an initial run of nodes from 29" (line 64); RangeAll ↔ GoodReach is unbounded (line 65); `drop_at_most_one, first_bad, bad_iff_terminal` (line 69).
- g2. A2: "Joint acting forces g² + h² < q#+2, hence gh < ρ. Equality is impossible because g²+h² ≡ 2 (mod 8) and q#+2 ≡ 0 (mod 4)" (line 109). Section A
- g3. A4 / A8: "Two legs are struck together only if g ∣ q#∓2, only at d ≡ 0 (mod g), and on the same leg type" (line 125); "A cross strike forces g ∣ q#" (line 180); "g acts on both members iff 15d ≤ ρ - g², which forces g ∈ U⁻" (line 181).
- g4. A5: R maps the acting ranges; "The sandwich G(low) ⊆ U⁻ ⊆ G(high) holds" (lines 136-138).
- g5. A6: low rule and high rule give "not-Range(q) ⟺ Loss_q = ∅ and S_q \ Strike(U⁻) ⊆ Gain_q" (lines 151-154).
- g6. A9: "A machine prime p strikes pair d iff 15d ≡ ±1 (mod p). d = 1 lies in a tooth iff p ∣ 224, i.e. p = 7. On the core d ≤ R ... G(low) = G(high) = U⁻" (lines 198-199).
- g7. B1: "If a prime g ≥ 7 strikes x and x+D, then g ∣ D(15D-1)(15D+1). D is blocked at q when D(225D²-1) is q-smooth" (lines 246-247). Proved; used in B4.
- g8. B2(a)/(c): triple law; "If Γ_q(2k+1) < q⁺, no k upper gears strike 2k+1 consecutive survivors" (lines 260-262). The 2k bound
- g9. B4 per-machine mechanism: "q = 11, 13: Γ < q⁺. q = 17, 19: no g-triple shape occurs in any 5-run. q = 23: 14 g = 29 placements, none aligned. q = 29: 4 aligned 5-runs ... Two leave D = 1, which is blocked. In the other two, no upper h completes the run. q = 31: 14 aligned 5-runs. One leaves D = 3, which is blocked. In the other 13, no h completes the run" (lines 275-279).
- g10. B6: "Γ_37(3) = 44 forces g ∈ {41, 43} and the shapes (0,11,41), (0,30,41), (0,20,43), (0,23,43)" (line 302); "No one-gear 4-run exists at q = 37: Γ_37(4) = 52 = τ_41(4) leaves only (0,11,41,52), which has 0 coverings" (line 305).
- g11. B8 alignment lemma: with other free gears fixed, at least ⌊R/G⌋ - 2n(k+1) - 2 values of v give aligned copies (line 314); "Two conditions are implicit and hold in every use: every free gear is ≤ q < every upper gear, and the window contains offset 0" (line 315). Flagged counting-type (line 333).
- g12. B9/B10: acting pair law (line 319) and "Acting is monotone: from h_g = ⌈(g²-1)/30⌉ upward" (line 325); "Alignment copies with v ≥ 1 lie at height ≥ M / ∏r_i" (line 328).

## Open leads

(Judged within this document only; nothing later in this document picks these up.)
- f1. "The range-window form, with bounds q < 30j-1 and 30j+1 ≤ q#, follows in one line from `blamed_iff_minFac` but is not in the file" (line 22).
- f2. "Minor: the one-letter global `RangeLine.P` can capture an auto-bound `P` in later RangeLine files" (line 23).
- f3. Kernel modules "none committed" / "All three files are untracked ... none is in defaultTargets. I did not rebuild anything" (lines 1, 3).
- f4. "Scope difference: the scratch file's copy-node results (nodes with 30 ∣ p+1, copy-node RNS → RangeCopy) are not in the repo. Twin-node NS and copy-node RNS are different hypotheses" (line 81).
- f5. A unfinished 1: "No coupling between the two members beyond the sandwich, the same-gear transfer through primes of q#∓2, and the Gain/Loss exceptions. The two-sided covering statement (U⁻ covers the low half with Loss empty, and U⁻ with Gain covers the high half) was reduced to, not attempted" (line 234).
- f6. A unfinished 2: "Whether d* lies in the core for every q ≥ 11 was measured only at q = 11..23" (line 235).
- f7. A unfinished 3: "The residue law for which products of two band primes land on high survivor legs (the structure of Gain_q) was not worked out" (line 236).
- f9. A unfinished 5: "No Lean" (line 238).
- f10. A unfinished 6: "The (g, h) distribution over doubly deleted pairs is described only structurally" (line 239).
- f11. B5: "The figure '18 instances with g = 41' is an unflagged count and not the total, since g = 43 was not enumerated" (line 296); "The totals 21 and B_2(37) = 5 are not recomputed" (line 297).
- f12. B: "Whether B_1(q) is bounded, and whether any bound in k alone exists" (line 338).
- f13. B: "N = 5 for one gear: the DFS is too slow beyond q = 47" (line 339).
- f14. B: "Two gears on 6 consecutive survivors at q = 37: partial, the rest timed out" (line 340).
- f15. B: "Γ_37(5) (not recomputed), and Γ_41(k) for k ≥ 3" (line 341).
- f16. B: "The first machine with a one-gear 4-run: 41, 43 or 47. q = 41 and 43 were only partly checked" (line 342).
- f17. B: "The q = 37 two-gear 5-run enumeration is partial: stopped at e = 52, and g = 43, 47 were not run" (line 343).
- f18. C: "Not re-checked: q = 31 scans, the covering DFS counts (8, 8, 1, 1; 428; Γ_37; Γ_41), and the alignment-lemma test" (line 364).
