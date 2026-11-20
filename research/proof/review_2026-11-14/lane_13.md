# Lane 13 reader report (review 2026-11-14)

Reader brief: report what is written; no evaluation, no outside knowledge. Line numbers are 1-indexed source lines of the named document.

## Files and line ranges read

File list source: research/proof/review_2026-11-14/lists/lane_13.txt (read first, lines 1-10).

| # | file | lines listed | lines read | read chunks (Read tool offsets) |
|---|---|---|---|---|
| 1 | research/proof/mirror_runs_2026-09-25.md | 1-365 | 1-365 | 1-190, 190-365 |
| 2 | research/proof/monotone_functional.md | 1-980 | 1-980 | 1-170, 170-369, 369-568, 568-777, 777-980 |
| 3 | research/proof/neighbour_profile.md | 1-464 | 1-464 | 1-235, 235-464 |
| 4 | research/proof/next_gap_closed_form.md | 1-79 | 1-79 | whole file in one read |
| 5 | research/proof/nth_prime_closed_form.md | 1-131 | 1-131 | whole file in one read |
| 6 | research/proof/opening_alignment.md | 1-486 | 1-486 | 1-250, 250-486 |
| 7 | research/proof/order_law_37_41.md | 1-356 | 1-356 | 1-180, 180-356 |
| 8 | research/proof/order_law_beyond_41.md | 1-875 | 1-875 | 1-175, 175-359, 359-543, 543-712, 712-875 |

Every line in the lane list was read, in the order listed: 8 documents, 3,736 lines. Nothing in the list was left unread. No file outside the list was opened (no other documents, lane files, scripts or data; no web search).

Conventions used below. Items are numbered per letter within each document (a1, b1, ...). Under e, the class (i)-(v) is the brief's; where the document gives a reason that is none of the five, the item says so instead of forcing a class. Under f, "nothing later picks up" is judged inside the document itself; pick-ups by a later document of this lane are listed in "Cross-document pick-ups" at the end. Under d, the attribution is exactly the source's ("the owner", "the manager", "the brief", "the project's rule").

---

## 1. research/proof/mirror_runs_2026-09-25.md (lines 1-365, whole file)

The document has three parts: PART 1 KERNEL (lines 1-89), PART 2 MATHS with sections A (95-239) and B (241-343), and C "MY RE-CHECKS" (345-365).

### a. OBJECTS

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

### b. EXACT LAWS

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
- b12. RangeReach `not_parent_unique`: "149 is a rung of both 29 and 59" (line 70); successor and rung lemmas `nextNode_unique, nextNode_le, exists_nextNode, exists_prevNode, rung_transport, overlap_agree, rungs_initial, rung_ge_next` (line 71).

Maths A (mirror pairs under acting):
- b13. A1 "Class form, PROVED": prime g > q strikes the low member iff d ≡ M ± t_g (mod g), the high member iff d ≡ -M ± t_g; both members survivors or neither, survivors iff gcd(225d²-1, M) = 1 (lines 99-101). Checks: q = 7..19 all gears all odd d; q = 23, 169 gears against 3,718,214 odd d, 0 mismatches; survivor formula q = 7..23, 0 mismatches (lines 102-104).
- b14. A2 "Acting windows, PROVED": low member deleted iff some upper g in a low class has 15d ≤ ρ - g²; high member deleted iff some upper h in a high class has 15d ≥ h² - ρ; joint acting forces g² + h² < q#+2, hence gh < ρ; g = h only when g ∣ q#∓2, d ≡ 0 (mod g), same leg type, g ≤ √ρ (lines 106-110). Checks q = 7..23, 0 low and 0 high mismatches (line 111).
- b15. A3 "Involution, stands": DD_q = Del ∩ (-Del), D(h,g) = -D(g,h) (lines 113-114). Tallies at q = 23 "Measurement only, not a result" (lines 115-120).
- b16. A4 "Leg classes, PROVED": leg classes in 15d-space a-1, a+1, 1-a, -1-a; two legs struck together only if g ∣ q#∓2, only at d ≡ 0 (mod g), same leg type; when g ∣ q#∓1 the four classes form the progression -3/2, -1/2, 1/2, 3/2 (lines 123-126).
- b17. A5 "5', PROVED": R order-reversing involution; g acts on the high member iff g² < ρ+15d, or g² = ρ+15d = 30(M-s)+1; sandwich G(low) ⊆ U⁻ ⊆ G(high) (lines 135-138).
- b18. A6 "Mean-height identity, PROVED; definitions corrected": Revealed_q = Loss_q ∪ (S_Q ∩ [1, M-1] \ Gain_q); low rule; high rule; composite legs of high S_Q copies are h·h' with √ρ < h < √(2ρ) and h' < 2√ρ; consequence "not-Range(q) ⟺ Loss_q = ∅ and S_q \ Strike(U⁻) ⊆ Gain_q" (lines 147-154). Series q = 7..23 "measurement only" (lines 157-165).
- b19. A8 "8', PROVED": for a survivor pair with gap d and prime g > q, g strikes both members iff g ∣ (q#-2)(q#+2) and g ∣ d; g acts on both iff 15d ≤ ρ - g² (lines 176-182).
- b20. A8 "Empty band (PROVED)": [1, w_g] contains no multiple of g iff q#/2 ∓ 1 = g(g+e) with e odd and 1 ≤ e ≤ 13, equivalently iff 2q# ∓ 4 + e² is a square (line 183).
- b21. A8 "Sole-striker set ⊆ primes of (q#∓2) in U⁻ (PROVED). Equality is measured at q = 13..23. It is strict at q = 11 (17)" (line 188).
- b22. A9 "Core, stands": machine prime p strikes pair d iff 15d ≡ ±1 (mod p); d = 1 lies in a tooth iff p ∣ 224, i.e. p = 7; on the core G(low) = G(high) = U⁻ (lines 197-199).
- b23. A11 "11', PROVED": root classes ±t(a-1), ±t(a+1), palindromic under d → -d which swaps low and high; 4 distinct classes iff g ∤ (q#-2)(q#+2), otherwise {0, ±2t} (lines 214-217).

Maths B (run laws for upper gears on survivors):
- b24. B1 "Distance law, PROVED from the centre law": if a prime g ≥ 7 strikes x and x+D, then g ∣ D(15D-1)(15D+1); D = 1 always blocked (lines 245-247). Blocked D ≤ 120 table q = 23..47 (lines 250-257). Re-check: 1290 struck pairs, 0 violations (line 356).
- b25. B2 "PROVED": (a) triple law; (b) c_g(L) formula and n ≤ Σ c_{g_j}(W+1) ≤ 2k⌈(W+1)/q⁺⌉; (c) if Γ_q(2k+1) < q⁺ no k upper gears strike 2k+1 consecutive survivors; (d) τ_g(N) (lines 259-263). "(a), c_g and τ_g are exact residue laws. The bounds in (b) and (c) are budget inequalities" (line 264).
- b26. B3 "Exact values": Γ_q(5) = 10, 13, 19, 28, 36, 41, 47 at q = 11..31; Γ_37(2..5) = 39, 44, 52, 60 (DFS); Γ_41(2) = 50; Γ_29(9..12) = 54, 59, 63, 67; Γ_31(9..12) = 67, 69, 74, 78 (lines 266-271).
- b27. B4 "Measured, exhaustive": at q = 11..31 no two upper gears strike 5 consecutive survivors, mechanism listed per q (lines 273-280).
- b28. B6: no one-gear 3-run at q = 11..31; at q = 37 exactly one copy in [1, M-1] starts a one-gear 3-run; no one-gear 4-run at q = 37 (lines 299-305).
- b29. B8 "Alignment lemma, PROVED by a counting argument": at least ⌊R/G⌋ - 2n(k+1) - 2 values of v give copies whose survivors in the window are exactly s+K (lines 313-314). Flagged test: 69 cases at q = 29, 31, 0 violations, minimum slack 3 (line 316).
- b30. B9 "Acting pair law, exact, PROVED": for prime g ≥ 7, j ≥ 1, 0 < D < g: g strikes and acts on both j and j+D iff D ∈ {σ_g, g-σ_g}, g ∣ 2j+D, and 30j+1 ≥ g²; leg form (lines 318-320). Re-check: 6,264,960 triples, 0 mismatches (line 360).
- b31. B10 "PROVED": (a) acting is monotone from h_g = ⌈(g²-1)/30⌉ upward; (c) n ≤ Σ c_{g_j}(s_n - max(s_1, h_{g_j}) + 1), "budget-type"; alignment copies with v ≥ 1 lie at height ≥ M / ∏r_i (lines 324-328).
- b32. Tooth law σ = (κg±1)/15 for primes up to 20000: 0 violations (line 358); c_g and τ_g formulas: 0 mismatches (line 359).

### c. UNEXPLAINED REGULARITIES

- c1. A8 existence clause: "every such prime in U⁻ has a survivor multiple in its band ... holds at q = 11..79" (line 186; re-check line 354). Measured; no mechanism given.
- c2. A8: "For q ≤ 3000, the only square is at q = 7 (q#-2, e = 5, g = 8), and 8 is not prime" (line 185; re-check line 354). Measured.
- c3. A8: sole-striker set equals primes of (q#∓2) in U⁻ "measured at q = 13..23", strict at q = 11 (line 188). Only the inclusion is proved.
- c4. A8: acting-both sets at q = 11..23 "each equal to the primes of (q#∓2) in U⁻, with every such d ≡ 0 (mod g)" (line 187).
- c5. A9: "d* lies in the core at q = 11..23" (line 201); "measured only at q = 11..23" (line 235).
- c6. A7: pairs whose high member is deleted only by a gear above √ρ "exist at q = 13, 17, 19, 23 and not at q = 7, 11" (line 173); re-run count without the "low also deleted" condition "0, 2, 14, 73, 882, 11133, which equals |Gain ∩ S_Q|" (line 174). Stated as an equality of series; no argument on the line.
- c7. B3: "The inner and cyclic values agree" for Γ_q(5) at q = 11..31 (line 267).
- c8. B4: at q = 29 and q = 31, in the aligned 5-runs not removed by a blocked D "no upper h completes the run" (lines 278-279). Stated as observed in the exhaustive scan.
- c9. B6: "No one-gear 3-run exists at q = 11..31" and at q = 37 "exactly one copy in [1, M-1]" (lines 300-301); "exactly one class is aligned" (line 303); "The two g = 43 classes are a mirror pair: 224657416074 + 22700521710 + 43 = M" (line 304).
- c10. B10(d): "Every instance above has every strike acting. The lowest instance is at 2749631283" (line 327).

### d. OWNER'S WORDS

none quoted. The document refers to "the request" (lines 20-21, "faithful to the request, with one flag against the request itself"), "the requested statement" (line 39), "the spec" (lines 77-78) and "the preamble" (line 155) without quoting them or naming who wrote them.

### e. CLOSINGS

- e1. (i) A5 literal "exactly onto" REFUTED: "the image misses its endpoint y = √(ρ+15d). Instance q = 13, d = 143, s = 429: Low legs: 12869 = 17·757, 12871 = 61·211; High legs: 17159 (prime), 17161 = 131²" (lines 139-141); further cases lines 142-144.
- e2. (i) A7 "REFUTED: the high member's deletion always comes from a gear ≤ √ρ": "Instance q = 13, d = 143: A(low) = {17, 61}, A(high) = {131}, and √ρ = 122.54" (lines 167-168); q = 23, d = 38699, A(high) = {10589} above √ρ = 10561.55 (lines 169-172).
- e3. (i) A8 "REFUTED: 'exactly' as a proved claim (the converse was not argued)" (line 191); strict at q = 11 (17): "d = 17: A(low) = {17, 29}, A(high) = {17}; d = 51: A(low) = {17}, A(high) = {17, 19}" (lines 188-190).
- e4. (i) A8 "REFUTED: 'no pair has A(low) = A(high) = {g}'. Instances: q = 17, d = 3059: 23 on 209369 and 301139; q = 19, d = 4321: 29 on 4785029 and 4914659; q = 23, d = 68679: 587 on 110516251 and 112576621" (lines 192-195).
- e5. (i) A10 "REFUTED: P_{d*} is doubly deleted": not doubly deleted at q = 7 "59, 61 | 149, 151", q = 11, q = 17, q = 19 (lines 204-209); doubly deleted at q = 13, 23 (lines 210-212).
- e6. (i) A11 "'4-class' REFUTED for primes of q#∓2": 3-class gears listed, e.g. "q = 11: 17 {0, 1, 16}" (lines 214, 218-223).
- e7. (i) B5 "REFUTED at q = 37: two upper gears never strike 5 consecutive survivors, i.e. the 2k bound at k = 2": five instances, first "2749631283 | {0, 9, 29, 30, 41} | ... 41 on 0−, 30+, 41−; 43 on 9−, 29+" (lines 284-293).
- e8. (i) B6 "REFUTED at q = 47 (the 2k bound at k = 1): gear 53 strikes the 4 consecutive survivors 247507649335490 + {0, 7, 53, 60}" (line 306).
- e9. (i) B7 "REFUTED: 2k bound at k = 3; three gears strike 7 consecutive survivors at q = 37": "185244748079 + {0, 3, 14, 16, 27, 44, 49}: 41 on {3, 14, 44}, 241 on {0, 16}, 331 on {27, 49}" and a second instance (lines 309-311).
- e10. (i) B9 "The literal ⇐ direction is REFUTED: g = 41, j = 2749631283, D = 11 (j+11 is not struck)" (line 321).
- e11. (i) Kernel: `no_node_region_17` dropped, "false for twin nodes because of (311, 313) between 17² and 19²" (line 88). Also dropped: `nc_of_ns` "(it follows from all_good_of_ns)" (line 88) - reason given, not one of (i)-(v).
- e12. Reason given, not one of (i)-(v): B4 "Wording correction: the uniform chain 'Γ_q(5) ≤ 47 < 2q⁺' is false at q = 11..19" (line 281); "The check line Γ_31(5) ≤ Γ_29(11) = 63 bounds a machine by a smaller one and is to be dropped" (line 282; repeated line 335).
- e13. Reason given, not one of (i)-(v): A6 "Correction 1: the preamble's Loss without the survivor condition is wrong from q = 29 on (29 is a machine gear at q = 29)" (line 155); "Correction 2: the reported Gain series was |Gain ∩ S_Q|, not |Gain|" (line 156).
- e14. (iv) B "Whether B_1(q) is bounded, and whether any bound in k alone exists. The only all-N route found is a density argument and is not claimed" (line 338).
- e15. (iv) flagged as counting, not stated closed: "B8, and the bounds in B2(b), B2(c) and B10(c), are counting- or budget-type" (line 333); "'18 instances', '428 coverings' and '3 of 18' are unflagged counts and not load-bearing" (line 334); section A "Counting: every tally above is descriptive measurement" (line 231); A3 "Measurement only, not a result" (line 115).
- e16. Kernel flag, not closed: `total_blame_iff_primorial` "is true but says nothing. For q ≥ 7, j = 1 (29, 31) is inside the bound and P 1 = 29 with 29² > 31, so both sides are false. For q < 7 both sides are vacuous" (line 21).

### f. LOOSE ENDS

(Judged within this document only; nothing later in this document picks these up.)

- f1. "The range-window form, with bounds q < 30j-1 and 30j+1 ≤ q#, follows in one line from `blamed_iff_minFac` but is not in the file" (line 22).
- f2. "Minor: the one-letter global `RangeLine.P` can capture an auto-bound `P` in later RangeLine files" (line 23).
- f3. Kernel modules "none committed" / "All three files are untracked ... none is in defaultTargets. I did not rebuild anything" (lines 1, 3).
- f4. "Scope difference: the scratch file's copy-node results (nodes with 30 ∣ p+1, copy-node RNS → RangeCopy) are not in the repo. Twin-node NS and copy-node RNS are different hypotheses" (line 81).
- f5. A unfinished 1: "No coupling between the two members beyond the sandwich, the same-gear transfer through primes of q#∓2, and the Gain/Loss exceptions. The two-sided covering statement (U⁻ covers the low half with Loss empty, and U⁻ with Gain covers the high half) was reduced to, not attempted" (line 234).
- f6. A unfinished 2: "Whether d* lies in the core for every q ≥ 11 was measured only at q = 11..23" (line 235).
- f7. A unfinished 3: "The residue law for which products of two band primes land on high survivor legs (the structure of Gain_q) was not worked out" (line 236).
- f8. A unfinished 4: "q ≥ 29 was not run, because the sieve to 6.5e9 exceeded the memory budget" (line 237).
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

### g. CONSTRUCTION ARGUMENTS

- g1. Kernel reach: "the reachable nodes are exactly an initial run of nodes from 29" (line 64); RangeAll ↔ GoodReach is unbounded (line 65); `drop_at_most_one, first_bad, bad_iff_terminal` (line 69). Stops at the hypotheses: "NS is stated conditionally" (line 78; "NS is conditional, with NSAll as the unconditional form", line 85).
- g2. A2: "Joint acting forces g² + h² < q#+2, hence gh < ρ. Equality is impossible because g²+h² ≡ 2 (mod 8) and q#+2 ≡ 0 (mod 4)" (line 109). Section A stops at line 234 ("The two-sided covering statement ... was reduced to, not attempted").
- g3. A4 / A8: "Two legs are struck together only if g ∣ q#∓2, only at d ≡ 0 (mod g), and on the same leg type" (line 125); "A cross strike forces g ∣ q#" (line 180); "g acts on both members iff 15d ≤ ρ - g², which forces g ∈ U⁻" (line 181). Stops at the existence clause measured only at q = 11..79 (line 186) and at "REFUTED: 'exactly' as a proved claim (the converse was not argued)" (line 191).
- g4. A5: R maps the acting ranges; "The sandwich G(low) ⊆ U⁻ ⊆ G(high) holds" (lines 136-138). Stops at line 139: "Refutation of 'exactly onto': the image misses its endpoint y = √(ρ+15d)".
- g5. A6: low rule and high rule give "not-Range(q) ⟺ Loss_q = ∅ and S_q \ Strike(U⁻) ⊆ Gain_q" (lines 151-154). Stops at line 236: "(the structure of Gain_q) was not worked out", and line 234.
- g6. A9: "A machine prime p strikes pair d iff 15d ≡ ±1 (mod p). d = 1 lies in a tooth iff p ∣ 224, i.e. p = 7. On the core d ≤ R ... G(low) = G(high) = U⁻" (lines 198-199). Stops at line 235 (d* in the core "measured only at q = 11..23") and at A10 refuted (line 204).
- g7. B1: "If a prime g ≥ 7 strikes x and x+D, then g ∣ D(15D-1)(15D+1). D is blocked at q when D(225D²-1) is q-smooth" (lines 246-247). Proved; used in B4.
- g8. B2(a)/(c): triple law; "If Γ_q(2k+1) < q⁺, no k upper gears strike 2k+1 consecutive survivors" (lines 260-262). The 2k bound stops at B5 line 284 (k = 2, q = 37), B6 line 306 (k = 1, q = 47), B7 line 309 (k = 3, q = 37); remaining question at line 338.
- g9. B4 per-machine mechanism: "q = 11, 13: Γ < q⁺. q = 17, 19: no g-triple shape occurs in any 5-run. q = 23: 14 g = 29 placements, none aligned. q = 29: 4 aligned 5-runs ... Two leave D = 1, which is blocked. In the other two, no upper h completes the run. q = 31: 14 aligned 5-runs. One leaves D = 3, which is blocked. In the other 13, no h completes the run" (lines 275-279). Stops at q = 37 (line 284).
- g10. B6: "Γ_37(3) = 44 forces g ∈ {41, 43} and the shapes (0,11,41), (0,30,41), (0,20,43), (0,23,43)" (line 302); "No one-gear 4-run exists at q = 37: Γ_37(4) = 52 = τ_41(4) leaves only (0,11,41,52), which has 0 coverings" (line 305). Stops at line 306 (q = 47 instance) and line 342.
- g11. B8 alignment lemma: with other free gears fixed, at least ⌊R/G⌋ - 2n(k+1) - 2 values of v give aligned copies (line 314); "Two conditions are implicit and hold in every use: every free gear is ≤ q < every upper gear, and the window contains offset 0" (line 315). Flagged counting-type (line 333).
- g12. B9/B10: acting pair law (line 319) and "Acting is monotone: from h_g = ⌈(g²-1)/30⌉ upward" (line 325); "Alignment copies with v ≥ 1 lie at height ≥ M / ∏r_i" (line 328). Stops at line 331: "No statement uses acting essentially. Acting enters only through the pointwise threshold h_g or as a pointwise check on instances".

---

## 2. research/proof/monotone_functional.md (lines 1-980, whole file)

Title (line 1): "Node 4.i.b.ii - A MONOTONE FUNCTIONAL OF THE MERGE CLOSURE". Sections 0 (pre-registration, 19-143), 1 setup, 2 operator, 3 candidates, 4 order table, 5 verdicts, 6 "the monotone one", 7 gate items, 8 what is new, 9 verdict, 10 dead ends.

### a. OBJECTS

- a1. Machine: "`M` a machine with gears `5..y`, period `P`, `N` openings, cyclic gap sequence; `q'` the next gear, `u = 6^{-1} mod q'`, `d = 2u mod q'`, teeth `{u, -u}`" (lines 27-28).
- a2. Letters: "`PAD` (`v = 0 mod q'`), `UP` (`+d`), `DOWN` (`-d`), `BAD` otherwise, legality = no two consecutive equal nonzero letters with pads transparent" (lines 28-30).
- a3. "`L(M)` the longest realised legal word, `J_max = L + 2`" (lines 30-31); "`L = max(L_bare, L_pad)`" (line 356).
- a4. "`a_L(q') = min(d, q' - d)`, the letter floor" (line 31); "which is `(q' -+ 1)/3` for the real teeth" (line 397).
- a5. The operator `T_{q'}`: "acts on the multiset of realised `K`-windows of consecutive gap sizes, `D_K^#(M)`, and returns `D_m^#(M + q')` exactly" (lines 33-34); written out at lines 184-190 (mark `o_i` STRUCK iff `o_i + z = 0` or `d (mod q')`; if `o_0` is unstruck the pair `(w, z)` is one opening of `M + q'`).
- a6. Branching identity (count side): "`n_J = C_{J-1} - 2 C_J + C_{J+1}` with `C_r = W_{r-1} + Z_{r-1}`" (lines 39-40, 192-193); size side "`m_{M+q'}(v) = sum_J sum over J-windows of span v of eps_J`, `eps_J in {0, 1, 2}`" (lines 193-195).
- a7. "`Q*_J(M; q')` is the largest span of a realised `J`-fusion; the record law is `F(M + q') = max_{J <= J_max} Q*_J(M; q')`" (lines 44-45); "a `J`-fusion is a run of `J` consecutive gaps of `M` whose two flanks are BAD and whose `J - 2` middles form a legal word" (lines 45-46).
- a8. "`F_J(M)` (the widest stretch of `M` carrying `J - 1` openings) is its free relaxation" (lines 47-48).
- a9. USEFUL: "A functional `Phi` on the closure's state is USEFUL if (i) `Phi(S) >= F(S)`, and (ii) `Phi(T_{q'} S) <= Phi(S) + c(q')` with `c` explicit and `c(q') <= q'`" (lines 50-52).
- a10. "`E_x(M) = sum over gaps of (g - x)_+`, and its densities `E_x / P` and `E_x / N`" (lines 84-85).
- a11. Second-largest realised gap value `F^{(2)}` and top-`J` sum of realised values (lines 81-83).
- a12. "`Phi_letter(M; q') = max_{J >= 2} [Q*_J - (J - 2) a_L(q')]` - the record's span with the mandatory interior cost removed" (lines 97-99); chain half "`Phi_3 = max_{J >= 3} [Q*_J - (J-2) a_L]`" (line 102).
- a13. The scale-free triple: "`W_1/N`, `Z_1/N`, `S = sum_{r>=2} C_r / N`, `Var(order)`" (lines 104-105); "`W_r/N` the legal-word density by depth, `Z_r/N` the all-pad density ... `Var(order) = 2[(q'-4) + S(q'-2)]/(q'-2)^2`" (lines 428-429).
- a14. "`mu(M) = P/N` be the mean gap and `X(M) = max_J (F_J(M) - J mu(M))` the maximum excursion" (lines 281-282); "`X = max_j S_j - min_j S_j` with `S_j = op(j) - jP/N`" (line 373).
- a15. Level-`k` admissible: "A `J`-word `(g_1, ..., g_J)` is level-`k` admissible iff every `k` consecutive entries of it lie in `D_k(M)`, the set of realised `k`-windows" (lines 479-481).
- a16. "`B_k(M; q') := max { span of a level-k admissible J-word that fuses at some phase, over J <= J_max }`" (lines 483-484).
- a17. "`k*`, the order of interaction the budget needs" = "the least `k` with `B_k <= F(M) + q'`" (lines 498-499, 517).
- a18. "`Phi(M; q') = B_{L(M)+1}(M; q')` = the widest span of a level-(L+1) admissible word, of order J <= J_max, that fuses at some phase of q'" (lines 762-763).
- a19. The band `[15, 36]` at `29 -> 31`: realised 3- and 4-piece fusions of m29 whose largest piece `a` lies in the band (lines 114-115).
- a20. Deletion phase: "copy `j` realises deletion phase `r_j = -u - jP (mod q')`, a bijection of `Z_{q'}`" (lines 180-181).
- a21. Instrument terms: `over0`, `loss` ("`loss = 0` certifies it", line 190), span threshold `theta` (lines 124, 161), `mmin` (line 589), base depth `K_0` (line 159).

### b. EXACT LAWS

- b1. `T_{q'}` reproduces the records: "`F = 5, 7, 11, 18, 25, 34, 43, 58, 88` at m7..m37 from the machine one rung below, with `over0 = 0` and `loss = 0` at every unpruned rung; `sum m = (q'-2) N` and `sum v m = q' P` exactly at all ten rungs" (lines 168-170); 91 at `37 -> 41` pruned (line 213). Status: M1 CONFIRMED (line 132), exact computation.
- b2. Budget on record: "Ten rungs, no violation; the slack is 4, 9, 9, 10, 12, 14, 20, 16, 7, 38 and is not monotone" (line 239). Measured, rungs `5->7 .. 37->41`, 0 exceptions.
- b3. `F_J` budget: "holds at `J <= 5` at every rung tested and FAILS at `J = 6, 7, 8` at the rung `19 -> 23`" (lines 276-278). Measured, 8 rungs.
- b4. "Law (proved here)": `F_J(M + q') - F_J(M) >= 2 J mu(M) / (q' - 2) - X(M)`, "which exceeds `q'` for every `J > (q' + X(M))(q' - 2) / (2 mu(M))`"; uses `mu(M + q') = mu(M) q'/(q'-2)` (lines 281-292).
- b5. "The second-largest realised value is budget-monotone at 9 of 9 rungs - increments 2, 3, 4, 6, 7, 10, 7, 15, 30" (lines 308-309); slack 5, 8, 9, 11, 12, 13, 22, 16, 7 (lines 667-668). Status: "a new measured law" (line 309), 0 exceptions in 9.
- b6. Top-3 value sum "fails from `13 -> 17` on" (lines 311-312, 676-680). Measured.
- b7. Excess: "`(a + b - x)_+ >= (a - x)_+ + (b - x)_+` for `a, b >= 0`" (line 331); "Every column rises at every rung, 0 exceptions in 54 entries" (line 684). Status: identity plus measurement.
- b8. `J_max` = "3, 2, 3, 3, 3, 4, 3, 5, 5, 4 - not monotone in either direction" (lines 352-353); "Eight of eight corpus entries reproduced" (line 352).
- b9. "`L_bare <= 5` is proved (docs/proofs/12, KERNEL)"; measured `L_bare` "1, 0, 1, 1, 1, 2, 1, 3, 3, 1 - at or below 3 everywhere on this ladder" (lines 356-358); `L_pad` "0, 0, 0, 0, 0, 1, 1, 1, 2, 2 here, and the corpus continues 2, 2, 3, 3 at m41, m43, m47, m53" (line 359).
- b10. Excursion: "`F(M) <= X(M) + mu(M)`" (line 374); `X` increments 33.06, 85.45, 109.71 against `q'` 17, 19, 23 (lines 382-384). Measured m5..m23.
- b11. `Phi_letter`: "monotone with `c(q') = q'` at 9 of 9 rungs (increments 4, 4, 5, 9, 6, 8, 16, 18, 17) and exceeds `F(M)` everywhere"; "its maximum sits at `J = 2` at 8 of 10 rungs" (lines 414-416); "`Phi_letter(M) < F(M + q')` at 7 of 10 rungs" (line 419).
- b12. "`W_1/N` is NOT monotone, at five of the ten rungs" (line 444); "`Z_1/N` is NOT monotone" (line 448); "`Var(order)` IS monotone, strictly decreasing at 9 of 9 rungs" (line 450). Measured.
- b13. `B_k` "Three facts hold by construction": `B_1 >= B_2 >= ... >= B_{J_max}`; `B_k(M; q') >= F(M + q')` for every `k`; `B_k(M; q') = F(M + q')` for `k >= J_max` (lines 489-494).
- b14. "The order law (measured, no exception)": "`k*(M; q') = L(M) + 1 = J_max - 1`"; "`B_{L+1} <= F(M) + q'` at 9 of 9 rungs where it is computable (m5..m31), margins ... 3, 6, 9, 7, 7, 13, 3, 16, 7"; "`B_L > F(M) + q'` at 7 of 7 rungs from `13 -> 17` upward"; "`k* = L + 1` at 6 of 6 rungs, 0 exceptions" (excluding `5 -> 7` and `11 -> 13`) (lines 521-538). "not pre-registered" (lines 141-143, 468).
- b15. "At level `k = L`, the maximum of `B_L` is attained at `J = J_max` at 7 of 7 rungs" (line 548). Measured.
- b16. Independence check: order table "identical" from `K_0 = 15` and `K_0 = 16` ladders; dictionary sizes 41, 730, 7,184, 45,854 at m29 and 55, 1,253, 15,019, 115,193 at m31 (lines 579-586).
- b17. Merge inequality: "if a `J`-run of `M + q'` is made by deleting `t` openings inside a run of `M`, then `F_J(M + q') >= F_{J+t}(M)`" (lines 641-642); at `19 -> 23` "`F_J(m23) = F_{J+t}(m19)` exactly for `J = 3..8`, with `t = 3, 3, 4, 4, 4, 4`" (lines 652-653).
- b18. `B_{L+1}`: increments "every one at or below `q'` (8 of 8)"; "`B_{L+1}(M; q') >= F(M + q')` by construction, at 9 of 9 rungs with overshoot 1, 3, 0, 3, 5, 1, 17, 0, 0" (lines 749-752). Measured.
- b19. Conditional theorem (6.2): "If `B_{L(M)+1}(M; q') <= F(M) + q'` for every anchored machine `M` and its next gear `q'`, the budget inequality holds at every rung, because `F(M + q') <= B_k(M; q')` for every `k`" (lines 770-771).
- b20. Band check (gate item 2): "The chain statement holds on the band at `29 -> 31`, exactly and completely: the maximum span of a 3- or 4-piece fusion whose largest piece lies in `[15, 36]` is 58, against the budget 74 - margin 16" (lines 881-883); complete enumeration, `n_2, n_3, n_4` reproduced "digit for digit" (lines 871-873).
- b21. Band mechanisms (measured at one rung): middle "exactly 10 at 19 of the 21 values of `a` in the band" (lines 889-890); "the largest piece that supports a fusion at all is 43 at `J = 2` ..., 35 at `J = 3`, 22 at `J = 4`" (lines 896-898); "The `a`-curve peaks in the interior" (lines 900-904).
- b22. Spectrum is not a state: "the best bound on `F(M + q')` derivable from the set of realised sizes alone ... is `B_1` ... and it exceeds the budget from the rung `13 -> 17` on, by a factor rising to 2.4 at `29 -> 31` (179 against 74)" (lines 201-203).
- b23. New corpus rows: "`F_9(m29) = 99` and `F_10(m29) = 110`" (lines 215-217); "`F(41) = 91` recomputed from the closure alone with the span-threshold prune, `over0 = 0` at all four rungs" (lines 940-942).

### c. UNEXPLAINED REGULARITIES

- c1. The order law `k* = L + 1`, "6 of 6 rungs, 0 exceptions" (line 538); "order `L + 1` always suffices, order `L` never does" (lines 540-541). Section 4.4 gives a description ("Why one step and not two", lines 555-563); the statement that would prove the sufficiency half is "Lemma (open)" (line 794).
- c2. `B_{L+1} <= F(M) + q'` at 9 of 9 computable rungs, margins 3..16 (lines 528-530). Measured; lemma open.
- c3. "The second-largest realised value is budget-monotone at 9 of 9 rungs" (line 308); "no argument here derives it from the first" (line 670); the stated mechanism is "a rung that moves `F` a long way tends to move `F^{(2)}` with it" (lines 671-672).
- c4. The `F_J` budget "holds at `J <= 5` at every rung tested" (line 276). No mechanism for the `J <= 5` half.
- c5. Equality at `19 -> 23`: "`F_J(m23) = F_{J+t}(m19)` exactly for `J = 3..8`" (lines 652-654): "The rung's own widest runs are simply the old machine's widest runs read `t` deletions later."
- c6. `Phi_letter` "monotone with `c(q') = q'` at 9 of 9 rungs" (line 414).
- c7. Budget slack on the record: "Ten rungs, no violation" (line 239) - the budget itself, measured.
- c8. "At level `k = L`, the maximum of `B_L` is attained at `J = J_max` at 7 of 7 rungs" (line 548).
- c9. Band: "The span-maximising `J = 3` witness has middle exactly 10 at 19 of the 21 values of `a` in the band", exceptions `a = 21` and `a = 31` named (lines 889-893).
- c10. Band: "The largest old piece falls with the depth of the chain ... 43 ... 35 ... 22" (lines 896-898); "At `J = 4` only `a = 21` and `a = 22` occur at all" (lines 903-904).
- c11. Measured `L_bare` "at or below 3 everywhere on this ladder, with its maximum at m29 and m31, not at the top" (lines 357-358) against the proved cap 5.
- c12. "`S`, which equals `W_1/N` to four figures" (lines 446-447).
- c13. `B_{L+1}` increments "every one at or below `q'` (8 of 8)" (line 750).

### d. OWNER'S WORDS

(No direct quotation marks around owner speech in this document; the items below are the document's reports of the owner.)

- d1. Line 4-5: parent node's "verdict the owner corrected on 2026-09-06: the closure is ROUTE-SHAPED, and 'nothing here bounds it' is a brick, not a verdict." Followed through: this node was opened to run the three named functionals the parent "never ran" (lines 6-7). What happened: verdict at lines 946-959 - "collapses onto the three statements, as pre-registered"; one survivor `Phi = B_{L+1}`, "not a route on its own".
- d2. Lines 8-9: "opened under the owner's rule that the motor's gate items are worked before the clutch." Followed through: gate item 3 is this branch (lines 7-8); gate items 1 and 2 carried "as exact finite checks" (lines 9-11). What happened: gate item 2 "passes with margin 16", gate item 1 "stays open" (lines 961-964).
- d3. Brief wording (author of the brief not named): "The brief allows the operator to act 'on gap multisets (or on the spectrum `C_r`)'. It cannot." (lines 197-198). What happened: the state is taken as the window multiset (lines 199-203).

### e. CLOSINGS

- e1. (iii) Theory T, pre-registered: "There is no useful functional of the closure that is not one of the three statements the tree already has, and the reason is dimensional ... `J = 1` the budget inequality, `J = 2` the pair statement (twin-Bertrand), `J >= 3` the chain statement" (lines 56-63). Stop rule: "Any sub-question that reduces to the pair statement or the chain statement is stopped in one line and named" (lines 125-126).
- e2. (iii) Candidate (a) `Phi = F`: "NOT A TOOL (fixed in advance)" - "it is monotone with `c(q') = q'` exactly when the budget holds" (lines 240-242); "`F(M+q') <= F(M)+q'` is the budget" (line 627).
- e3. (i) and (ii) Candidate (b) `F_J` ladder: "REFUTED at `19 -> 23`" - "`F_6`: 50 -> 77, an increment of 27 against `q' = 23`" (line 277); refuting merge "m19: 12 2 5 10 8 5 3 4 3 25 (10 gaps, span 77) / m23: 12 7 23 3 4 28 (6 gaps, span 77)" (lines 637-638); "impossible uniformly in `J`, not merely refuted" by the Law of 3.2 (lines 288-292, 661-662).
- e4. (i) Candidate (b') top-3 sum: "REFUTED at `13 -> 17`" - increments "7, 8, 11, 20, 21, 29, 23, 44, 84 against `q'` = 7, 11, 13, 17, 19, 23, 29, 31, 37" (lines 676-680).
- e5. (ii) Candidate (b') second-largest value: "monotone and true at every rung, useless as a bound" - "`F^{(2)} < F` by definition, so a bound on it bounds nothing" (lines 673-674).
- e6. (ii) Candidate (c) excess: "REFUTED as a route, by an identity rather than by a rung" (line 335); "As a bound it is circular: `E_x(M) >= F(M) - x`" (line 334).
- e7. (i) Candidate (d) `J_max`: "not useful, on both counts" - values "3, 2, 3, 3, 3, 4, 3, 5, 5, 4", "a small integer while `F` runs 2 to 91" (lines 352-354).
- e8. (i) Candidate (e-i) `X`: "REFUTED at `13 -> 17`, and then twice more" - increments 33.06, 85.45, 109.71 against 17, 19, 23 (lines 382-386); "Any functional that lets `J` run free measures equidistribution, not the record" (lines 390-391).
- e9. (iii) Candidate (e-ii) `Phi_letter`: "`Q*_2 <= F(M) + q'` IS the pair statement, which `objects_ledger.md` lists as the conjecture in disguise (at column 0 it reads `2 d_0 <= F + q'`, and every route to it is twin-Bertrand)" (lines 416-418); "stopped in one line as the pair statement (stop rule of 0.3)" (lines 731-732). Also data: "`Phi_letter(M) < F(M + q')` at 7 of 10 rungs" (line 419).
- e10. (i) Candidate (e-iii) `W_1/N`, `S`: non-monotone "at five of the ten rungs: `7 -> 11` (0 -> 0.044444) ..." (lines 444-447); `Z_1/N` "rises again at `23 -> 29` (7.545e-07 -> 9.734e-06, a factor of 13)" (lines 448-449).
- e11. (ii) Candidate (e-iii) `Var(order)`: "monotone and empty" - "All three are dimensionless and bounded ... so whatever their monotonicity they cannot bound a record that grows without bound" (lines 457-461).
- e12. (i) "the spectrum as the operator's state": dies at `13 -> 17` - "`B_1` ... is 33 against a budget of 28, and 179 against 74 by `29 -> 31`" (line 979).
- e13. (i) "`B_k` at fixed `k`, as a monotone functional": "`B_1` at `19 -> 23` (+47), `B_2` at `19 -> 23` (+26), `B_3` at `29 -> 31` (+42)" (line 980).
- e14. (iii) The survivor `Phi = B_{L+1}`: "It is not a route on its own, because its two remaining costs are exactly the tree's own open items: a cap on `L` (gate item 1) and one finite-order lemma about the deepest fusion" (lines 951-953). M7 "stands: no functional tested here is both useful and proved" (lines 953-955).
- e15. Not closed, status recorded: gate item 1 "Status: OPEN" (line 863); gate item 2 "DONE and PASSES at `29 -> 31` ... It is one rung and one band; the gate item as a general statement is untouched by it" (lines 906-908).

### f. LOOSE ENDS

(Judged within this document; documents 7 and 8 of this lane, order_law_37_41.md and order_law_beyond_41.md, are read later in the lane and may pick some of these up - see their sections.)

- f1. "The rung still undecided. At `37 -> 41` ... `D_3(m37)` is still unavailable. What is known is `B_2 = 161 > 129`, hence `k* >= 3`; and `L(m37) = 2`, so the law predicts exactly `k* = 3`. That is the law's next test and a real one" (lines 588-595); table entries "?" at line 514.
- f2. "Lemma (open)" (lines 794-796), with "the exact instance to attack first" (line 815): "if `(a,b)` and `(b,c)` are realised 2-windows of `M`, `b` is a letter ... and the two flanks are BAD, then `a + b + c <= F(M) + q'`" (lines 799-801).
- f3. "(i) A cap on `L`" - gate item 1 "Status: OPEN" (lines 789-791, 863); "`L_pad` is the open half ... Nothing on this instrument caps it" (lines 358-360).
- f4. Gate item 2 "as a general statement is untouched" (lines 907-908).
- f5. The second-largest-value law: "kept as a new measured law" (line 674), no derivation.
- f6. Result outputs "untracked" (lines 13-14, 150).
- f7. `F_J` rows at m37 beyond `F_3` are "-" ("the instrument's depth ran out", lines 247-248, 261).

### g. CONSTRUCTION ARGUMENTS

- g1. Operator state: "Adding `q'` makes `q'` copies of `M`'s period, and copy `j` realises deletion phase `r_j = -u - jP (mod q')`, a bijection of `Z_{q'}`" (lines 180-181). Stops at lines 198-200: "The spectrum of `M` does not determine the spectrum of `M + q'`, because the new sizes are sums over consecutive runs: the operator's state is the window multiset `D_K^#(M)` and nothing smaller."
- g2. Mean-gap law: "the `F_J` budget must fail for all large `J`, at every rung ... the mean gap itself grows by the factor `q'/(q'-2)` per rung" (lines 288-290). Stops at lines 290-291: "The bound is weak (it predicts failure beyond `J = 404` at `19 -> 23`, where the true first failure is `J = 6`)".
- g3. Excess: "fusing gaps can only move excess mass up, and fusing is what a rung does" (lines 331-332); "a rung is nothing but merges; the number of gaps falls by the factor `(q'-2)/q'` while the mass above `x` cannot fall at all, so the density must rise" (lines 685-687). Ends at "there is no decreasing functional in this family" (line 333).
- g4. `L_pad`: "a PAD letter is any gap divisible by `q'`, so the padded alphabet is nonempty as soon as the machine realises the size `q'`, which it does from m19 on ... `L_pad` grows because the padded alphabet grows with the machine" (lines 361-364). Stops at line 365: "Gate item 1 stays OPEN; this branch adds the ladder values and the mechanism, not a cap."
- g5. Letter floor: "Every middle of a `J`-fusion is a letter, hence `= 0` or `+-d (mod q')` and so at least `a_L(q')`" (lines 396-397). Stops at lines 415-417: "its maximum sits at `J = 2` ... `Q*_2 <= F(M) + q'` IS the pair statement".
- g6. "Why one step and not two. At `k = J_max - 1` exactly one term of the record law is relaxed ... only the joint realisability of the two flanks with everything between them is dropped. At `k = J_max - 2` two consecutive de Bruijn steps are free ... Two free de Bruijn steps buy the record twice; one free step does not" (lines 555-563). Stops at "Lemma (open)" (line 794).
- g7. Merge pull-back: "if a `J`-run of `M + q'` is made by deleting `t` openings inside a run of `M`, then `F_J(M + q') >= F_{J+t}(M)` ... no rung can help, because `t` is set by the arithmetic of the deletions and not by `q'`" (lines 641-656).
- g8. Record: "the record of `M + q'` is a fusion of a run of `M`, so `F` is moved by the deepest fusion available" (lines 625-626). Stops at line 627: "`F(M+q') <= F(M)+q'` is the budget."
- g9. `J_max`: "`J_max` is set by the longest legal word over the new gear's alphabet, so it is a property of the incoming gear's letter structure and of the machine's realised gaps, not of the machine's size" (lines 697-699).
- g10. Excursion: "it is the accumulation of the `2/q'` density loss over a quarter of a period, which is exactly what a rung does to a long run" (lines 712-714).
- g11. "the failures are the shadow of the mean gap. Every rung multiplies the mean gap by `q'/(q'-2)` and adds at most `q'` to the record; a functional survives only if its dependence on the machine is confined to a bounded number of consecutive gaps ... a rung welds at most `J_max = L + 2` consecutive gaps into one, and the order at which that weld can be read off is one less than the weld's own length" (lines 833-838). Stops at 6.3: "Two items" remain, a cap on `L` and the open lemma (lines 787-796).
- g12. Band chain: "The `J = 4` extremal is `(2, 21, 10, 22)`: middles `21 = +d` then `10 = -d`, alternating, because two equal consecutive nonzero letters are illegal. The chain buys its span with the flanks and pays the minimum the alphabet allows in the middle" (lines 893-895); "a 4-chain cannot contain a piece above 22" (line 898). Stops at line 907: "It is one rung and one band".
- g13. Theory T dimensional argument: "A functional that bounds `F` must be measured in columns and must therefore grow along the ladder at least as fast as `F` does; the closure's own invariants ... are scale-free and bounded, so they cannot bound anything that grows" (lines 57-60).

---

## 3. research/proof/neighbour_profile.md (lines 1-464, whole file)

Title (line 1): "The neighbour-sum profile law (branch 2g.i, prover, 2026-09-05)". Sections 0 (pre-registration and scorecard, 16-92), 1 setup, 2 results, 3 what is new, 4 toward the root, 5 exceptionless statements, 6 verdict, 7 dead ends, 8 scorecard filled.

### a. OBJECTS

- a1. "Machine `M = {5..y}`, period `P = prod_{g in M} g`, column `k` is the pair `(6k-1, 6k+1)`. Gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`" (lines 20-21).
- a2. "Gap convention (max-gap): a gap is the distance between consecutive openings, taken cyclically over the period. `F(M) = max gap`. A gap of size `s` has `s - 1` blocked columns strictly inside it" (lines 22-24).
- a3. "The profile. For a realised gap size `v`, `N(v) := max over gaps of size v of (left neighbour gap + right neighbour gap)`. The 3-run span at that maximum is `N(v) + v`" (lines 25-26).
- a4. "The threshold. `v_0(M) :=` the least `v` such that `N(w) <= F(M) + 1` for every realised `w >= v`" (lines 27-28).
- a5. "Letters. `a = 2 round(q'/6)`, `b = q' - a`, for the incoming gear `q'`" (line 29).
- a6. "Attainment terms. `Q*_J(M; q')` = the largest span of a word-legal `J`-run (file 16); `Q*_1 = F(M)`, `Q*_2 = F_2(M)`, and `F(M + q') = max_J Q*_J` (the attainment identity)" (lines 30-31).
- a7. "`F_2(M)` is the largest sum of two gaps sharing an opening; write `N(0) := F_2`" (line 147).
- a8. Counterfactual family: "same gears, teeth at `+-v_g` with `v_g` uniform in `1..(g-1)/2`" (lines 210-211).
- a9. Glue construction: for four consecutive openings `x_0 < x_1 < x_2 < x_3` with `L, v, R`, a map `sigma : M -> {left, right}` and `z` the CRT solution of `z = x_0 + 1 (mod g)` for left gears, `z = x_0 + v + 1 (mod g)` for right gears (lines 234-239).
- a10. Concatenation test versions: "Version A is the manager's shift (`v + 1`, no hole; success proves `N(v) <= F + 1`); version B is the shift `v` with the hole (success proves `N(v) <= F_2`)" (lines 262-264).
- a11. "`p_g` for the distance from `x_1` leftward and `q_g` for the distance from `x_2 = x_1 + v` rightward to `g`'s nearest strike, and `d_g = 2u_g`" (lines 313-314).
- a12. Gear-5 weight: "the number of ordered class pairs realising a gap `= s (mod 5)` is `w(s) = 3, 1, 2, 2, 1` for `s = 0, 1, 2, 3, 4`" (lines 297-299).
- a13. Literal depth-3 maximum "(letters only) ... `max(N(a)+a, N(b)+b)`" and `Delta_3 = Q*_3^literal - F_2` (lines 201-203).
- a14. L6: "`left tiling = negated right tiling gear by gear`, equal exactly on gears dividing the opening's column" (lines 70-71); "a gear's left offset set is the negation of its right offset set, equal exactly when `g | x`" (lines 311-312).
- a15. The two-colouring covering condition: "for every 3-run of `M` with middle `v >= 6` there is a two-colouring of the gears whose CRT re-phasing blocks the glued target" (lines 388-390).

### b. EXACT LAWS

- b1. `v_0` (cap `F+1`) = 7, 6, 8, 8, 6, 21, 8 at m11..m31 (lines 118-126). Measured, full periods.
- b2. E1: "`N(v) <= F_2(M)` for every realised gap size `v >= 6`: 0 exceptions at m11, m13, m17, m19, m23, m29, m31 -- every gap of every full period, 6,226,553,025 gaps at m31 alone. Tight once (`N(7) = 55 = F_2` at m29)" (lines 413-415; table 150-158; "Zero exceptions over seven machines and 6.4 billion gaps", line 160). Status: "Measured, not proven" (line 386).
- b3. "The glue lemma (proved here; new)": (i) "the column `z + L - 1` is an opening of `M`, for EVERY `sigma`"; (ii) if the two flank ranges at `z` are all blocked then `F_2(M) >= L + R` (lines 234-250). E2: "0 of the 426 successful glues had it blocked" (lines 416-417).
- b4. Concatenation test: version B succeeds at 426 of 446 attaining runs with `v >= 6` (95.5%), version A at 230 of 446 (52%), m13..m23 (lines 267-273); at the letters B 66 of 68, A 28 of 68 and "0 of 8 at m19 and m23" (lines 275-277). Measured, exact by CRT over all `2^k` assignments.
- b5. L6 across a gap: "`p_g + q_g = -v, -v + d_g, or -v - d_g (mod g)`, the first case exactly when the two ends use the SAME tooth" (lines 317-319). E3: "0 violations in 2,389,350 (gap, gear) pairs (m13 full, m17 full, m19 sampled at 200,000 gaps)" (lines 418-419).
- b6. E4: "`F(M + q') = max_J Q*_J(M; q')` at all seven rungs m11 -> m13 .. m31 -> m37, against the recorded `F` ladder `11, 18, 25, 34, 43, 58, 88`" (lines 420-421). Attaining terms table lines 170-178.
- b7. E5: "Each of the gear-5-rare sizes 4, 6, 9 has a strictly smaller gap count than both its neighbours at every machine that realises it: 17 of 17" (lines 422-423).
- b8. E6: "The global maximum of `N` sits at `v <= 5` at all seven machines (`v = 1, 5, 2, 2, 4, 3, 2`), and the maximum over `v >= 6` sits at `v = 7` at m17..m31" (lines 424-425); "`N(6) < N(7)` at m17, m19, m23, m29, m31" (line 303).
- b9. "`Q*_3^literal - F_2 = -3, 2, 0, 2, 4, 3, 2`, which is the recorded `Delta_3` ... at all seven machines" (lines 202-203).
- b10. `N(a) - F` = "-3, +1, -1, 0, -1, +5, -2 at m11..m31" (line 138); `max_{v >= 6} (N(v) - F) = 3, 1, 3, 3, 1, 12, 8` (line 142).
- b11. Family (measured, 180/200/200 members): `F+1` form with `v_0 <= a` at 58%, 43%, 61%; `F_2` form with threshold `<= 6` at 98%, 95%, 94% (lines 213-220).
- b12. "`F_2 - F = 4, 5, 7, 6, 5, 12, 10` against `a = 4, 6, 6, 8, 10, 10, 12`: it FAILS at m17 (7 > 6) and at m29 (12 > 10)" (lines 400-401).
- b13. "Proven, and used" (cited): merge law and chain law (file 05, T1-T5); attainment identity (file 08); "the hypothesis-free triple inequality `g_L + w + g_R <= F_2 + min(g_L, g_R)` (file 16, Theorem D), which is exactly `max(L, R) + v <= F_2` and does NOT give `L + R <= F_2`"; middle-sum lemma (file 16, Theorem A); L6 (lines 379-385).
- b14. "`F({5..37}) = 88` reproduced from m31's period alone by `max_J Q*_J(m31; 37) = Q*_4 = 88`, with the maximising word `(28, 37, 12, 11)`" (lines 356-358).
- b15. Sole strikers on the m23 run `(10, 10, 23)`: "every gear is a sole striker somewhere in the run -- 5 at eight offsets, 7 at five, 11 at four, 13 at three, 17 at two, 19 at two, 23 at one -- which is L4 on this run" (lines 283-285).

### c. UNEXPLAINED REGULARITIES

- c1. `N(v) <= F_2(M)` for `v >= 6`, 0 exceptions over seven machines (line 160). Partial mechanism only (glue lemma); "Measured, not proven" (line 386). No reason given for the threshold 6.
- c2. The 20 version-B glue failures: "What is true of all 20 failures: they sit at the four smallest `v` in the law's range, where the flanks are longest" (lines 292-294); "the failures are not explained by" the tested hypothesis (line 292).
- c3. "The global maximum of `N` sits at `v <= 5` at all seven" (lines 163-164); spikes at "`v = 2` at five of seven machines" (lines 162-163).
- c4. Family: "94-98% of members obey it at the same threshold 6, and no member exceeds threshold 11" (lines 227-228); "the same ~90%-structural signature L6 has on this family" (lines 229-230).
- c5. Version A at the letters: "0 of 8 at m19 and m23 -- the tight glue stops working at the letters exactly as the machine grows, one rung before the `F + 1` law itself fails" (lines 277-278).
- c6. "`Delta_3 in [-3, +4]` (on record)" (line 387). Listed under "Measured, not proven".
- c7. "The depth-3 maximiser is a LETTER middle at m13, m17, m19, m23, m29 -- and at m31 it is the PADDED middle `v = 37 = q'`" (lines 185-186).
- c8. P5 held: attaining term is `Q*_3` or `Q*_4` from m19 (`J = 4, 3, 3, 4`), never `Q*_2` (line 461).
- c9. The maximum of the profile over `v >= 6` at `v = 7` (line 161): a mechanism "for the SHAPE only" is given (gear-5 weight, lines 296-305), "nothing is claimed past it" (line 307).

### d. OWNER'S WORDS

none attributed to the owner. The spawning idea is attributed to "the manager" (the document does not say whether this is the human):
- d1. Lines 4-8: "the manager's observation in `research/anchor235/r45/results/spectrum_profile.txt` that the maximum neighbour sum of a gap of size `v` is capped by `F(M) + 1` once `v` is above a small threshold, uniformly over gap sizes". Followed through: yes, this branch. What happened: "the `F + 1` law is REFUTED at m29, at the letter itself" (line 116); "The manager's reading of the m23/m29/m31 records as `N(letter) = F(M) - 1, F(M), F(M) - 1` is right only at the first" (lines 136-138); "the manager's observation held only through m23" (lines 339-340); "That closes the manager's route as posed" (line 375).
- d2. Line 371-372: "The question as posed -- 'what would have to be proved for `N(v) <= F + c` (any constant `c`) for all `v >= v_0` with `v_0` below the letters' -- has no answer, because that statement is false." (Poser not named.)

### e. CLOSINGS

- e1. (i) Theory T / D1, the `F + 1` profile law "DEAD": "m29, `N(10) = 48 > 44 = F + 1`, run `(18, 10, 30)`; and 39-57% of the counterfactual family" (lines 429-430; 128-136; 441).
- e2. (i) D2, constant-`c` version: "`max_{v >= 6} (N(v) - F) = 3, 1, 3, 3, 1, 12, 8`, while the chain needs `c <= a - 1 = 3, 5, 5, 7, 9, 9, 11`; m29's 12 is over" (lines 141-143; 442-443).
- e3. (ii) D3, tight glue (version A) as a proof of any `F`-form bound: "Blocked in principle by part (i) of the glue lemma (the middle column is always open), and in practice 0 of 8 at the letters of m19 and m23" (lines 444-446; 257-259).
- e4. (i) D4, refuted mechanism hypothesis: "Present at 8 of 8 failures but also at 72 of 118 successes at m19" (lines 447-448; 289-292).
- e5. Reason given, not one of (i)-(v): D5, the profile at the letters - "It is `Delta_3` (`2, 0, 2, 4, 3` at m13..m29, matching the record), stopped as a rediscovery" (lines 449-450; "stopped here as a known result", lines 204-205).
- e6. (i) D6, "`v_0` as a stable machine invariant. It runs `7, 6, 8, 8, 6, 21, 8`" (line 451; line 140).
- e7. (ii) and (i) "Is the concatenation construction the proof? No, on two independent counts. (a) Even at 100% it proves only `N(v) <= F_2`, by part (i) of the glue lemma ... (b) The `F_2` cap does not close the one-letter chain ... requires `F_2(M) - F(M) <= a(q')` ... it FAILS at m17 (7 > 6) and at m29 (12 > 10)" (lines 395-401).
- e8. (iv) "the second half is node 5b's quantity, where the only route on record is a conditional-mean statement that cannot supply an extremal bound" (lines 403-404).
- e9. (iv)-type stop by reference to the wall: "Recorded as a mechanism for the SHAPE only; turning a multiplicity into a maximum is the rate-to-maximum step of the wall's face A4, and nothing is claimed past it" (lines 305-307).
- e10. (i) The profile as a route: "Status: FACT (exact, kept), not a route -- it does not close the chain because `F_2 - F <= a` fails at m17 and m29" (lines 433-434; 406-409).
- e11. (i) Family reading: "the `F + 1` form is not a property of two-class machines at all -- 39% to 57% of members break it, the worst reaching `v_0 = 20` at m19 (member teeth `(2,2,5,3,7,3)`, `F = 20`, `F_2 = 39`) ... It is not that the law needs the real teeth: the law is false" (lines 222-225).
- e12. (ii) L6 across a gap as a source of `v`-dependence: "L6 constrains the two FIRST STRIKES jointly and says nothing joint about the two LENGTHS, which is R3.h.i's verdict at a junction, unchanged across a gap" (lines 325-326).
- e13. Stop rule (pre-registered): "any sub-question that reduces to the peel bound, the triple inequality or the middle-sum lemma (file 16) is stopped in one line and cited, not re-derived" (lines 91-92).
- e14. Predictions closed in the scorecard: P1, P3 (first clause), P4, P6, P7, P8 "REFUTED" with numbers (lines 457-464).

### f. LOOSE ENDS

(Judged within this document.)

- f1. "Child branch opened by this one: the two-colouring covering condition, 426/446, residue at `v` in `{6,7,8,11}` ... whether it can be proved is untested" (lines 435-437); "The lowest-order interaction not yet proven, and the next child branch" (line 388).
- f2. The 20 version-B failures (m17 `v=6` (2); m19 `v=6` (4), `v=7` (2); m23 `v=7` (6), `v=8` (4), `v=11` (2)) are not explained (lines 270-273, 292-294).
- f3. "`N(v) <= F_2(M)` for `v >= 6`" is "Measured, not proven" (line 386).
- f4. "m29 is where the mid-range gap sizes happen to reach `F + 2`, and nothing forbids a recurrence" (lines 140-141).
- f5. "any successor of it must be stated against `F_2`, not against `F`" (line 409).
- f6. "So the profile at the letters is not the whole of `Q*_3` from m31 on" (lines 187-188) - the padded middle `v = 37` at m31.
- f7. Family: "a proof of `N(v) <= F_2` for `v >= 6` cannot be purely family-combinatorial either (2-6% of members break it), but it is close" (lines 228-229).

### g. CONSTRUCTION ARGUMENTS

- g1. Glue lemma (i): "For a left gear `z + L - 1 = x_0 + L = x_1 (mod g)` and `x_1` is an opening, so `g` misses it; for a right gear `z + L - 1 = x_0 + v + L = x_2 (mod g)` and `x_2` is an opening, so `g` misses it. Every gear is one or the other, so nothing strikes `z + L - 1`" (lines 243-246). "the glue always leaves a hole, so it produces an adjacent PAIR, never a single run" (line 258). Stops at lines 252-255 (part (ii) needs the flanks blocked: "In practice gears assigned to one side also strike the other side at their translated phase, and the test below uses the machine itself") and at the unproven covering condition (lines 388-393).
- g2. P7 pre-registration: "The two residues differ by exactly `v + 1`, so a gear used on BOTH sides forces `g | v + 1` ... gear 5 must serve both flanks whenever both exceed five columns and `5 | v + 1` only for `v = 4, 9, 14, ...`" (lines 65-68). Stops at the scorecard: "P7 ... REFUTED -- version A 52%, version B 95.5%" (line 463).
- g3. Gear-5 weight: "Openings lie in classes `{0, 2, 3}` mod 5, so the number of ordered class pairs realising a gap `= s (mod 5)` is `w(s) = 3, 1, 2, 2, 1` ... That is why the maximum of the profile over `v >= 6` sits at `v = 7`: 6 is a `w1` (rare) size and 7 is the first `w2` size at or above 6" (lines 297-305). Stops at lines 305-307: "Recorded as a mechanism for the SHAPE only; turning a multiplicity into a maximum is the rate-to-maximum step of the wall's face A4, and nothing is claimed past it."
- g4. L6 across a gap: "Since `x_1 - p_g = +-u_g` and `x_2 + q_g = +-u_g`, `p_g + q_g = -v, -v + d_g, or -v - d_g (mod g)`" (lines 315-317); "the class `0` ... is available at a gap only when `g | v`, and `g | v` is precisely the condition under which a single gear could serve both flanks of the glue" (lines 327-329). Stops at lines 325-326: "says nothing joint about the two LENGTHS".
- g5. Sole strikers: "every gear is a sole striker somewhere in the run ... so no gear is idle and no gear can be dropped" (lines 283-285). No continuation.
- g6. "At `v = 2` version B succeeds 0 of 20 times, which it must: at m19, m23, m29 the bound it would prove is false there. Every B success had its middle column open (0 of 426 blocked), as part (i) forces" (lines 278-280).
- g7. Why the law would matter: "at `v = a` or `v = b` the 3-run is exactly a one-letter merge, so `Q*_3 = max(N(a) + a, N(b) + b) <= F + 1 + b = F + q' + 1 - a` ... It needs `v_0 <= a`" (lines 39-41). Stops at line 128-129: "At m29 the threshold is 21 against a letter of 10 ... it is AT the letter."
- g8. `F_2` cap and the chain: "It gives `Q*_3^literal <= F_2(M) + b`, and the budget `F + q' = F + a + b` then requires `F_2(M) - F(M) <= a(q')`" (lines 398-400). Stops at line 401: "it FAILS at m17 (7 > 6) and at m29 (12 > 10)".

---

## 4. research/proof/next_gap_closed_form.md (lines 1-79, whole file)

Title (line 1): "The next prime gap as a closed form, from what the machine has established (2026-09-10)". "Assembled from results on record; each piece carries its status" (line 3).

### a. OBJECTS

- a1. "Closed form": "an explicit finite expression in the machine's residues that evaluates to the gap with a certificate, not a formula in p alone" (lines 3-5).
- a2. The mex form of the next opening: "for a gear set G of m gears all larger than 2m, the next open pair after x is x + mex{ (-x) mod g, (-x - 2) mod g : g in G }" (lines 10-12).
- a3. The in-use form with a certificate: "replace each gear's residue by its arithmetic progression truncated at a bound B: M_B(x) = mex of the union over gears of { r_g + k g <= B }, with r_g the gear's residues after x" (lines 19-22).
- a4. Core / tail: "on a stretch of L slots the gears at most 6L + 1 (the core) decide, the gears above (the tail) contribute at most one domino each" (lines 23-25).
- a5. The fold: "gears 2 and 3 leave the slots (6j - 1, 6j + 1); gears 2, 3, 5 leave the anchor's cycle of 30 with its three slots per cycle" (lines 26-27).
- a6. The assembled function: "C = the primes at most B (the core) and T = the primes in (B, sqrt(p + B)] (the tail). Then g(p) = mex( U_core(p, B) union { (-p) mod q : q in T } ) where U_core(p, B) = the union over q in C of { ((-p) mod q) + k q : k >= 0, <= B }" (lines 33-38).
- a7. The folded form: U_core "loses its three smallest progressions, replaced by 'the next anchor-open position after p', a lookup in one cycle of 30" (lines 53-55).
- a8. The twin version: "g_2(p) = mex(U_core^2 union { (-p) mod q, (-p-2) mod q : q in T })"; "The next twin after p is p + g_2(p)" (lines 76-79).

### b. EXACT LAWS

- b1. Mex form: "KERNEL `TopMachine.mex_form`, round 34" (line 10); "Sharp: it fails as soon as a gear is at most 2m" (line 13); single-tooth version "KERNEL `triple_mex_form` for the three-tooth case" (lines 14-16).
- b2. "The true hypothesis (top_machine_5.md, L50): the mex form is exact iff the machine's record is below its smallest gear, F_top < q', not 'gears > 2m'" (lines 17-18). Status as cited: L50 of top_machine_5.md.
- b3. In-use form: "(top_machine_5.md, L57; exact on 890,501 walks)" - "if M_B(x) < B the answer is exact (every strike below B is listed)" (lines 19-22). Measured, 890,501 walks.
- b4. Core / tail split: "KERNEL `loaded_record_rule`, round 36" (line 23).
- b5. Square-root rule: "KERNEL `OneStepE.blocked_iff_sqrt` ...: a number below P^2 with no prime factor below P is prime" (lines 28-29).
- b6. Assembled `g(p)`: "certified exact whenever g(p) < B" (lines 38-40). Status: assembled from the pieces above; no separate kernel name.
- b7. Twin version: "exact when g_2 < B (top_machine_5.md L57 measured this on {5..31}; the free-regime half is `mex_form` in the kernel)" (lines 77-79).

### c. UNEXPLAINED REGULARITIES

none.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. (v)-type, stated from absence on the record with no refuting instance or proof: "It is not a formula in p alone. The residues (-p) mod q for q up to sqrt(p) are the information; no expression on the record compresses them" (lines 63-64); "no such formula exists on the record" (line 5).
- e2. (iii) and (iv): "A bound on g(p) from the expression would need a bound on the mex over the residues ... that is the record of the machine {primes <= sqrt(p)} on a stretch, the object of research/proof/step_evidence.md, and for the prime gap it is Jacobsthal's function j(P_sqrt(p)), bounded in print only by counts (the largest gap between integers coprime to a primorial). So the closed form gives the gap with a certificate but no bound; the bound is the same wall as the step" (lines 67-72).
- e3. (ii)-type, argument in the document: "The only situation where the mex collapses to one residue per gear with no truncation is the free-manifold regime (every gear above the record), which the primes never satisfy because 2, 3, 5, 7 are gears" (lines 64-66).

### f. LOOSE ENDS

- f1. A formula in p alone: "the last section says what one would require" (lines 5-6); what is stated is that "no expression on the record compresses" the residues (line 64). Nothing later in this document takes it further.
- f2. A bound on `g(p)`: "would need a bound on the mex over the residues, i.e. on the longest run of consecutive positions each hit by some residue progression" (lines 67-68). Left at "the same wall as the step" (line 72).

### g. CONSTRUCTION ARGUMENTS

- g1. Mex form: "Each gear contributes one residue per tooth and the least excluded value is the walk. Sharp: it fails as soon as a gear is at most 2m (a gear that small strikes twice within the walk)" (lines 12-14).
- g2. Tail and core: "a gear q > B strikes at most one position in (p, p + B], namely its first multiple after p, at offset (-p) mod q. Why the core needs its progression: a gear q <= B strikes about B/q positions in the stretch" (lines 42-44).
- g3. Certificate: "then every strike of every gear below sqrt(p + B) on (p, p + B] is in the set, and by the square-root rule the least missing position is prime" (lines 39-40).
- g4. "the free-manifold regime (every gear above the record), which the primes never satisfy because 2, 3, 5, 7 are gears" (lines 65-66).
- The chain g1-g4 stops at lines 71-72: "So the closed form gives the gap with a certificate but no bound; the bound is the same wall as the step."

---

## 5. research/proof/nth_prime_closed_form.md (lines 1-131, whole file)

Title (line 1): "The nth prime as a closed form, from what the machine has established (2026-09-11)". "Companion to `next_gap_closed_form.md`" (line 3).

### a. OBJECTS

- a1. "The stack by squares from base 2. Cut c_1 = 2. Given c_k, let p_k be the first prime at or above c_k and c_{k+1} = p_k^2. Section k is the integers in [c_k, c_{k+1}); machine k is the set of primes at most p_k (its gears). The first five cuts are 2, 4, 25, 841, 727609, 529420677769" (lines 11-14).
- a2. "The count of a section, n_k = the number of open members of machine k in section k (plus its resident gears). N_k = n_1 + ... + n_{k-1} is the number of primes below c_k" (lines 22-23).
- a3. "The walk of machine k is the sequence of its open members in increasing order. The next open member after y is y + mex of the union over gears g of the progression { ((-y) mod g) + j g : j >= 0 } truncated at a bound B, certified exact when the mex is below B" (lines 24-27).
- a4. The assembled function: "p_n = c_k + W_k( n - N_k ), k the unique index with N_k < n <= N_{k+1}, where W_k(j) is the offset of the j-th open member of machine k in section k, produced by the walk started at c_k" (lines 32-35).
- a5. Stretch count: "a stretch (x, x + 6L] and the core t = 6L + 1"; "Omega_core(x, L) = #{ m in (x, x + 6L] : no prime <= t divides m }"; "S_tail(x, L) = #{ m in (x, x + 6L] : m = P1 P2, P1 <= P2 primes > t }" (lines 56-63).
- a6. Folded form: "p_n = 30 m_n + r_n, r_n in {1, 7, 11, 13, 17, 19, 23, 29}" for n >= 4 (lines 97-100).

### b. EXACT LAWS

- b1. Square-root rule on a section: "(proof skeleton step 3; kernel `OneStepE.blocked_iff_sqrt`, `CoreLeftover.twin_of_rough`) ... on section k the primes are exactly the open members of machine k, together with the gears that sit in the section" (lines 15-21).
- b2. `p_n = c_k + W_k(n - N_k)`: "Checked against sympy's `prime(n)` at 15 of 15 values of n across the first four sections (n = 1 .. 58175)" (lines 39-40); section table lines 42-48; "p_147 = 853 ..., p_1000 = 7919, p_10000 = 104729, p_58175 = 721859 all exact" (lines 50-51).
- b3. Stretch count: "Whenever x + 6L < t^3: pi(x + 6L) - pi(x) = Omega_core(x, L) - S_tail(x, L)" (lines 57-59). Kernel cited: `CoreLeftover.primeOrSemiprime_of_rough_lt_cube` (line 66), `TopMachineRecord.loaded_record_rule` (line 69). "Checked at 12 of 12 random stretches, x from 9.6 x 10^6 to 8.5 x 10^8, L in {50, 100, 200, 400}" (lines 74-75). Labelled "KNOWN VARIANT" (line 88).
- b4. Twin version of the count: "`CoreLeftover.leftover_eq_card_twins`" (line 93).
- b5. Fold: "Gears 2, 3, 5 leave eight residues in every cycle of 30 (1, 7, 11, 13, 17, 19, 23, 29)" (line 97); "the walk is shorter by the factor 30/8" (line 104).
- b6. Count's mean: "each machine removes half the numbers it sees and a quarter of the slots that reach it (proof skeleton step 11, proved as a count via Mertens)" (lines 120-122).

### c. UNEXPLAINED REGULARITIES

none.

### d. OWNER'S WORDS

- d1. Not attributed by name: "(the project's rule: find new maths, do not translate known results)" (line 119). Followed through in this document: the Willans-kind formulas "are not sought here" (lines 118-119); the count's mean "is not re-derived here" (line 124).

### e. CLOSINGS

- e1. (v)-type, stated from absence on the record: "It is not a formula in n alone. A formula in n would be a closed form for W_k(j) ... no expression on the record compresses the iterate, and the same wall stands here as for the next gap" (lines 112-115).
- e2. (iii): "With a = pi(t) this is Meissel's formula (1870), pi(x) = phi(x, a) + a - 1 - P_2(x, a) for a >= pi(x^(1/3)), restricted to an interval: KNOWN VARIANT" (lines 87-88).
- e3. (iii) and (iv): "The known formulas for p_n in n alone (sums of floors over the counting function, of the Willans kind) encode the sieve count in a formula and are not on the record; they are not sought here" (lines 117-119).
- e4. (iv): "The count's mean is on the record as a statement about machines ... (proof skeleton step 11, proved as a count via Mertens) ... That is the one line the record spends on the asymptotic; it is not re-derived here" (lines 120-124).
- e5. Verdict: "FACT, not a route ... no formula in n alone exists on the record, and the obstruction is the same object as the step" (lines 128-131).

### f. LOOSE ENDS

- f1. Section 5 of the stack: "(not walked; 5.3 x 10^11 members)" (line 48).
- f2. "A formula in n would be a closed form for W_k(j), the j-th open position of a machine on a stretch, i.e. for the iterated mex over the gears' residues; no expression on the record compresses the iterate" (lines 112-114).

### g. CONSTRUCTION ARGUMENTS

- g1. Square-root rule on a section: "a member of section k greater than 1 with no prime factor among the gears of machine k is prime, because its least prime factor would otherwise exceed p_k and its square would exceed c_{k+1}. Conversely every prime in section k either is a gear of machine k (only possible in the two lowest sections, where p_k lies inside its own section) or has no gear as a factor" (lines 16-20).
- g2. Stretch count: "a member of the stretch with no prime factor at most t and below t^3 is a prime or a product of exactly two primes above t ...; the core's open members are therefore the primes plus those products, and the products are the tail's strikes on core-open members (each tail gear strikes at most one position in the stretch ...)" (lines 65-69).
- Both stop at lines 114-116: "the same wall stands here as for the next gap ...: a bound on any single step is the record of the machine {primes <= sqrt(p)} on a stretch, the object of the step."

---

## 6. research/proof/opening_alignment.md (lines 1-486, whole file)

Title (line 1): "Openings aligning with the engine's twin slots (R4.c.v, prover, 2026-09-07)". Parts: header and owner's mechanism (1-26), pre-registration (28-123), scorecard (125-139), setup (141-171), spectrum (173-273), engine's gap (275-332), first gear (334-362), forced alignment (364-402), laws (404-420), what is new (422-432), verdict (434-452), dead ends (454-470), open items (472-486).

### a. OBJECTS

- a1. "ENGINE (primes <= q; twin slots = engine-open pairs, a fixed residue pattern mod q#)" (lines 15-16); twin slots "(pairs (n, n + 2) with both members coprime to q#)" (lines 10-11).
- a2. "MANIFOLD (primes in (q, Q], teeth 0 and -2 on pairs, dominoes {x, x + 2})" (lines 16-17).
- a3. "OPENING (a maximal run of L consecutive manifold-open pairs n, n + 1, ..., n + L - 1)" (line 17).
- a4. "the run ceiling q' - 3 (L10, kernel `run_lt`, `run_attained`)" (line 18).
- a5. "smooth zone [1, Q], quiet zone (Q, Q^2], TURN m = (mQ, (m + 1)Q] (the scratch lane's word), charge s x P (air s, fuel P)" (lines 18-19).
- a6. Block form: "An opening of length L >= 2 at n is the same thing as a maximal block of L + 2 consecutive manifold-open INTEGERS n, n + 1, ..., n + L + 1"; "An opening of length 1 is an open pair (n, n + 2) whose middle n + 1 may be struck" (lines 32-38).
- a7. Per-gear factor: "f(k) = prod_g (g - k)/g, and the count of openings of exactly L >= 2 per period is the second difference W [f(L + 2) - 2 f(L + 3) + f(L + 4)] (L11)" (lines 41-45).
- a8. "S_L = {r mod q# : some r + i, 0 <= i < L, is a slot}" (line 51).
- a9. Smooth vector: "an open integer m in turn t is s x P with q-smooth s <= t (or an ember), so a block of consecutive open integers carries a SMOOTH VECTOR (s_0, ..., s_{L+1})" (lines 58-60). Ember: "(a q-smooth number above Q)" (lines 262-263).
- a10. Aligned opening / slot-holding block: "A block holds a slot iff s_i = s_{i+2} = 1 for some i <= L - 1 (both members coprime to q#), i.e. iff it holds a twin prime pair (below Q^2)" (lines 61-62).
- a11. Models: "`real` = phase zero, `rand:<seed>` = every gear strikes one random class of integers, `adv` = the V12 one-tooth adversary on the fuel with the phases saved by research/valves/r2" (lines 146-147).
- a12. The V12 adversary: "one-tooth free-phase adversary (each gear removes one class of the FUEL, phases chosen greedily to empty the pure charge in turns 1..60)" (lines 378-379).
- a13. Onset threshold: "the minimum of max_i s_i over all blocks" of L + 2 consecutive integers, slot-holding and slot-free (lines 150-152, 249-250).
- a14. Exhaust cap: "an engine-and-manifold-open pair below Q^2 is a twin (exhaust cap)" (lines 11-12).

### b. EXACT LAWS

- b1. "V20 (openings are blocks; EXACT, proof above). Opening of length L >= 2 = maximal block of L + 2 consecutive manifold-open integers; per-gear factor (g - L - 2)/g" (lines 406-407; 175-180).
- b2. "V21 (period alignment uniform and phase-blind; EXACT, CRT). Over a period q# W, openings of length L start in every class mod q# exactly count(L) times; |S_L| / q# of them hold a slot; the same at every phase. 0 mismatches in 15 stages x 3 phase sets x 3 engines" (lines 408-410; 336-353).
- b3. "V22 (onset of openings; EXACT, 0 exceptions in 65,115). An ember-free opening with smooth vector (s_i) lies in turn >= max s_i. Thresholds: slot-free openings from turn L + 2; slot-holding from turn 6 (L = 2), 12 (3 <= L <= 8), 16 (L = 9), 18 (L = 10)" (lines 411-413; 245-263). Thresholds "searched to n = 2 x 10^7" (lines 249-250).
- b4. "V23 (the quiet-zone excess; MEASURED with mechanism). The opening count in (Q, Q^2] exceeds CRT by a factor rising with L (1.09 to 1.38 at (5, 10^4), to 4.2 at L = 10, (11, 10^4)); the free-phase copy is at 1.00" (lines 414-417; 212-226).
- b5. "V24 (alignment on the zone generic; MEASURED). The fraction of openings of length L holding a slot is 0.78 to 1.0 times |S_L| / q#, every run, every length with >= 100 openings; no length is always aligned; slots per opening at most ceil(L / 6)" (lines 418-420; 302-315).
- b6. "Law (measured, 7 of 7): the ceiling is attained below Q^2 whenever the CRT count of the ceiling length is at least 1, and the measured count is 1.1 to 4.6 times the CRT count"; "the one absence is (11, 10^3)" (lines 234-237). Density of a block of q' - 1 consecutive open integers "is exactly prod_{g in (q, Q]} (1 - (q' - 1)/g)" (lines 228-229).
- b7. Run ceiling: "No opening exceeds the ceiling q' - 3 in any real or random-phase run (0 of 5.4 million at (5, 10^4), 0 of 316 million at (5, 10^5))" (lines 163-165); kernel `run_lt`, `run_attained` (line 18).
- b8. Engine facts (exact, mod q#): "3 slots mod 30 (11, 17, 29), longest blocked run of pairs 11; 15 slots mod 210, longest blocked run 29; 135 slots mod 2310, longest blocked run 41"; |S_L| values (lines 167-171).
- b9. Period fractions: "at q = 5: |S_L| = 3L for L <= 4, i.e. exactly 1/10, 1/5, 3/10, 2/5 of the openings of length 1, 2, 3, 4 hold a slot, and 3/5 of the LONGEST openings hold none" (lines 52-53).
- b10. Slots per opening: "0 or 1 for every length up to 6 in every run; two slots in 1 opening of length 7 at (7, 10^4) and in 4, 3, 2 openings of lengths 7, 8, 9 at (11, 10^4); never three" (lines 277-278).
- b11. Twins by length of opening: "(5, 10^4): 404,635 of 440,107 (91.9 %) in openings of length 1 ..."; "Per pair of an opening the slot rate is flat: 0.081, 0.092, 0.097, 0.095 at (5, 10^4)" (lines 325-332). Measured.
- b12. First aligned opening of length 4 "at 20,476 / 185,529 / 1,885,304 for Q = 10^3, 10^4, 10^5 (turn 20, 18, 18)" (line 138; lines 366-376). Measured.
- b13. Adversary: aligned fractions uniform "0.097, 0.201, 0.304, 0.408 (L = 1..4) at (5, 10^4)"; "first aligned opening of every length <= 4 is in turn 61"; "it breaks the run ceiling (1,809 openings over the ceiling at (5, 10^4), longest 9 ...)" (lines 382-389). Measured.
- b14. Validation: open-pair counts equal "the scratch lane's charge counts exactly"; slot-holding openings sum to "the twin counts" 8,134 / 440,107 / 27,411,455 (lines 159-163).

### c. UNEXPLAINED REGULARITIES

- c1. Law of the longest "(measured, 7 of 7)": ceiling attained below Q^2 whenever the CRT count is at least 1 (lines 234-235). Measured.
- c2. V23 excess factors: listed under "Measurement with no structural content: the exact excess factors of V23 per (q, Q, L)" (lines 476-477); the mechanism given is in words and called "a heuristic, not a law" for a closed form (line 486).
- c3. V24 deficit: "the 0.8 deficit at L = 1" (line 477); values 0.80, 0.81, 0.84 / 0.82, 0.79 / 0.83, 0.78 (lines 304-305).
- c4. The turn of the first aligned opening of length 4: "pinned just above the onset threshold 12 of V22 by the density of slot-holding blocks there" (lines 374-375); turns 20, 18, 18 (line 465).
- c5. Onset thresholds of slot-holding blocks: "the data says 12 for 5 <= k <= 10 and 16, 18 for k = 11, 12" (lines 481-482); no closed form.
- c6. Largest lengths at q = 7, 11: "hold a slot in 11 of 14 and 5 of 6 cases, which is 0.79 and 0.83 against uniform 0.54 and 0.55 (small counts; the random-phase copy gives 4 of 7 and 4 of 11 at the same lengths)" (lines 321-323).
- c7. "The slot's position inside an aligned block is uniform: L = 4 at (5, 10^4): 341, 363, 359, 324 at positions 0..3" (lines 312-313).
- c8. "The member between the twin carries air 6 most often (307 of the 1,387 aligned length-4 openings at (5, 10^4), then 12: 162, 18: 131, 30: 136, 24: 74)" (lines 313-315).
- c9. "The first slot-holding openings of length 2 are ember-seeded at every Q: 2,591 (with 2,592 = 2^5 3^4), 21,598 (with 21,600 = 2^5 3^3 5^2)" (lines 270-272).
- c10. "the first opening of length 4 at q = 5 is slot-free in all three runs" (lines 265-266).
- c11. Per-pair slot rate "flat: 0.081, 0.092, 0.097, 0.095" (lines 330-331).

### d. OWNER'S WORDS

- d1. Lines 3-7: "Spawned by the owner's mechanism of 2026-09-07: the manifold has periods of alignment, runs of gaps and openings, evidenced by the longest gap being the period of its first gear (all teeth aligned) and the longest opening being the arc of its first gear; if the longest opening aligns over the engine's twin slots, which occur at a definite frequency that phase-aligns one or more slots, that is the proof, within or outside the certified range." Followed through: yes, this branch (R4.c.v). What happened: "The owner's mechanism - the longest opening aligning over the slots - is refuted as a forcing" (lines 438-439); verdict "ROOT" (line 436).
- d2. Lines 9-13: "Deliverable in the owner's words: whether the manifold's openings (maximal runs of consecutive manifold-open pairs on the raw line) align with the engine's twin slots (pairs (n, n + 2) with both members coprime to q#) so that some opening below Q^2 must hold a slot; an engine-and-manifold-open pair below Q^2 is a twin (exhaust cap), so an aligned opening below Q^2 is a twin prime pair sitting inside a manifold opening." Followed through: yes. What happened: scorecard line 132, "GENERIC: over a full period the alignment is exactly uniform and phase-blind (V21 ...); on the quiet zone the aligned fraction is 0.8 to 1.0 times the uniform value at every length (V24); the first aligned opening grows linearly with Q; the identity 'aligned opening = twin' makes the forcing question the root (ROOT)".
- d3. Lines 85-87 (A-P4, "the owner's prediction on the scorecard"): "Owner: long openings always contain a twin slot, and there is a threshold L* below the ceiling above which every opening holds one." Followed through: tested. What happened: scorecard line 131, "REFUTED with counts: openings of the ceiling length holding a slot 1,387 of 3,634 (q = 5, 10^4), 31,091 of 78,660 (10^5), 97 of 247 (10^3); 11 of 14 (q = 7, 10^4), 4 of 6 (10^3); 5 of 6 (q = 11, 10^4) ... no length with 20 or more openings is always aligned"; "No threshold L*" (lines 317-323).
- d4. Line 132 (scorecard row): "Owner: the slot frequency phase-aligns with the opening pattern so an opening must hold a slot below Q^2". Prover's prediction "generic, not forced"; verdict "GENERIC" (as d2).
- d5. Line 15: "Vocabulary (the owner's, canonical)". Followed through: used throughout the document.
- d6. Attributed to "the manager", not the owner: "the manager's size fact (ii) 'may not occur below Q^2 at all for large q'" (lines 76-77); scorecard rows "Manager (i): the longest opening q' - 3 is far shorter than the engine's longest blocked pair run" - "HOLDS, exact" (line 129) and "Manager (ii): the longest opening is rare, density about exp(-(q' - 1) sum 1/g), may be absent below Q^2 for large q" - "HALF" (line 130).

### e. CLOSINGS

- e1. (i) Owner's "Long openings always hold a slot": "refuted at every length with 20 or more openings (2,247 slot-free of 3,634 at the ceiling of (5, 10^4)); at the ceiling of q = 7 and 11 by 3 of 14 and 1 of 6" (lines 461-463).
- e2. (ii) Period-level phase alignment: "Alignment over a full period is EXACT and GENERIC ... gcd(q#, W) = 1 ... over full periods every alignment statistic is phase-blind" (lines 47-57); V21 "EXACT, CRT" (line 408).
- e3. (iii) The forcing question: "ROOT. An opening below Q^2 holding an engine slot is a twin prime pair, exactly (exhaust cap), so 'some opening holds a slot below Q^2' is 'there is a twin in (Q, Q^2]', the conjecture with the window cut to the quiet zone, restated" (lines 436-438); "'the zero-phase manifold's openings hold a slot in every zone' is the conjecture (V12's verdict, unchanged)" (lines 398-400); "Root question in disguise: any opening holding a slot below Q^2; the first aligned opening's position; the aligned count in any turn" (lines 478-479).
- e4. (iv) "So the alignment fact is 'phase zero plus a count', the root, not a new invariant" (lines 122-123, pre-registered A-P7); "The counting content is the twin count" (line 400); "Measurement with no structural content: the exact excess factors of V23 per (q, Q, L); the twin-by-length percentages; the 0.8 deficit at L = 1" (lines 476-477).
- e5. (i) A-P1, "the quiet zone thins the spectrum below CRT: refuted by every real run (ratio 1.14 at L = 1, 1.69 at L = 4, (5, 10^3)); the zone ENRICHES it" (lines 456-458).
- e6. (i) "'The longest opening is absent below Q^2 for q >= 11': refuted at (11, 10^4), 6 openings of length 10, the first at 3,822,027 holding the twin (3,822,029, 3,822,031)" (lines 459-460).
- e7. (i) "A structural bound on the first aligned opening: refuted by the linear growth 20,476 / 185,529 / 1,885,304 with Q; only the turn is pinned (20, 18, 18), by V22 plus density" (lines 464-465).
- e8. (ii)/(iii) "Alignment as an invariant separating the real manifold from the adversary: over the period both are uniform (V21); on the range the adversary is steered to zero exactly where it chose to be and uniform elsewhere (turn 61 on); the separation is V12's phase zero, not alignment" (lines 466-468).
- e9. Dropped with a stated reason: "The mean smooth part of aligned versus slot-free long openings as a discriminator: dominated by embers (means 244 vs 37,855 at (5, 10^4), L = 4); dropped" (lines 469-470).
- e10. (iii) V23's mechanism: "Prior art, one line: the factor e^gamma is Mertens' constant, the truncated deficit is Buchstab's function below 1; neither is new, and the branch uses them only to place the excess" (lines 224-226); "V23's mechanism is Mertens and Buchstab in the machine's words (prior art, one line, not new)" (lines 427-428).
- e11. Stated without instance: "Toward the root: nothing here forces a slot into an opening below Q^2" (lines 429-430).
- e12. (iii)-type label on an open item: V23's excess factor closed form "a heuristic, not a law" (line 486).

### f. LOOSE ENDS

(Judged within this document.)

- f1. "Genuinely open on the part alone: a closed form for the onset threshold of a slot-holding block of k consecutive integers as a function of k and the engine (the data says 12 for 5 <= k <= 10 and 16, 18 for k = 11, 12; the attack is the exact minimisation over residue patterns mod 2^a 3^b 5^c, a finite computation per engine, and its formalisation)" (lines 480-483).
- f2. "whether V23's excess factor at the ceiling length has a closed form in u = log x / log Q and the block's smooth vector (an integral of prod 1/log(x/s_i) over the zone against the CRT product)" (lines 483-486).
- f3. The turn of the first aligned opening: "what is bounded is its TURN, pinned just above the onset threshold 12 of V22 by the density of slot-holding blocks there" (lines 373-375). Listed under "Root question in disguise" (line 478); not taken further.
- f4. Ember seeding: "the first twins in long openings are ember-seeded" (line 402); "below turn 6 a twin can sit in an opening of length 2 only next to an ember" (line 273). No follow-up in this document.
- f5. The top lengths at q = 7, 11 above uniform (11 of 14, 5 of 6; "small counts") (lines 321-323). Not taken further.
- f6. The adversary's excess over CRT "by a different mechanism (the rough parts (m + i)/s_i of a block are not consecutive, so one class per gear covers fewer of them than g - k phases would)" (lines 391-393): stated, not tested.
- f7. Outputs "gitignored" (line 26).

### g. CONSTRUCTION ARGUMENTS

- g1. Block form: "pairs n and n + 1 open give the integers n, n + 1, n + 2, n + 3 open, and inductively the block; maximality of the pair run is maximality of the integer block because n + 1 and n + L are open, so the struck member of the bounding pairs n - 1 and n + L is n - 1, respectively n + L + 2" (lines 33-36). "The run ceiling L <= q' - 3 is the integer statement 'no gear q' misses q' consecutive integers' read on blocks" (lines 38-39).
- g2. Per-gear factor: "A gear g misses k consecutive integers in exactly g - k of its g phases (for k <= g)" (lines 41-42); "adding a gear g multiplies the number of blocks of length k, aligned or not, by exactly g - k" (lines 339-340).
- g3. Period alignment: "The engine's slot set is q#-periodic, the manifold's opening set is W-periodic, gcd(q#, W) = 1. In one period q# W the starts n of the openings of length L hit every residue class mod q# exactly count(L) times. Hence the fraction of openings of length L holding at least one slot is exactly |S_L| / q#" (lines 47-50); "So whatever 'structured alignment' exists can only live on a RANGE" (lines 57-58). Stops at lines 429-430 ("nothing here forces a slot into an opening below Q^2") and line 436 ("ROOT").
- g4. Onset law on blocks: "an open integer m in turn t is s x P with q-smooth s <= t (or an ember) ... no block with a given vector exists before turn max s_i" (lines 58-61); "An ember-free opening of length L in turn t has every member s_i x P_i with P_i a prime above Q, so t >= max_i s_i" (lines 245-246).
- g5. A-P3: "for L >= 2 the block contains an even integer, so turn >= 2; for L >= 4 the block has three evens, one a multiple of 4 and one a multiple of 6, so turn >= 6 at q = 5 unless an ember lands in it" (lines 81-83).
- g6. V22 mechanism: "the member between the twin is a multiple of 6 with air 6 only if it is 2 mod 4 and not 0 mod 9, and then the even two steps away is 0 mod 4 and carries air 4 x 5 = 20 when it is also 0 mod 5, or the block's other multiple of 6 is 0 mod 4 and carries 12; every slot-holding block of 5 or more consecutive integers pays air 12 somewhere. So the SLOT-HOLDING long openings enter the quiet zone TWICE as late (turn 12) as the slot-free ones" (lines 257-262). Stops at lines 480-483 (closed form for the threshold "Genuinely open").
- g7. Slots per opening: "an opening of length L holds at most ceil(L / 6) slots because consecutive slots are at least 6 apart, and the ceiling q' - 3 is below the mean slot spacing 10, 14, 17.1" (lines 279-281).
- g8. V23 mechanism: "with every phase zero the fuel is the primes above Q, whose density at height y is 1/log y ... an open integer with smooth part s has its fuel at height y / s, where primes are denser still. A block of L + 2 consecutive open integers carries L + 2 such factors ... so the excess compounds with L" (lines 215-220). Stops at lines 224-226 ("Prior art, one line: ... Mertens' constant ... Buchstab's function") and line 486.
- g9. V24 deficit: "a slot-holding block has two members with air 1 (the twin), which get no height boost, while a slot-free block of the same length can put air on every member" (lines 306-308).
- g10. Longest openings sit high: "a block of 10 or 12 consecutive open integers must fuel every member, and the multiples of 8, 9, 12, 7 x 6, ... among 12 consecutive integers have large air" (lines 242-243).
- g11. A-P4 prover's argument: "the earliest long blocks start at residues whose forced smooth parts are smallest, and those blocks, e.g. 1..6 mod 30 with smooth parts (1, 2, 3, 4, 5, 6), hold no slot; a slot-holding block of 6 needs its middle multiple of 6 fuelled at s >= 6 and its other evens at s >= 2, 4, so it enters later" (lines 90-93).
- g12. Adversary and phase zero: "a gear g at nonzero phase kills the fuel class c_g and lets the multiples of g through, so the adversary is a machine on the fuel, not a manifold on the integers" (lines 389-391); "the real manifold cannot steer because every phase is zero" (line 398). Stops at lines 398-400: "'the zero-phase manifold's openings hold a slot in every zone' is the conjecture (V12's verdict, unchanged)."

---

## 7. research/proof/order_law_37_41.md (lines 1-356, whole file)

Title (line 1): "The order law out of sample at 37 -> 41". "Node 4.i.b.ii (`research/proof/monotone_functional.md`), item U2 of the whole-tree review (`research/proof/tree_review.md` section 3). The review left one rung of the order law undecided and named the number that would decide it. This document decides it" (lines 3-5).

### a. OBJECTS

- a1. The order law, restated: "`k*(M; q') = L(M) + 1 = J_max - 1`, where `B_k(M; q')` is the widest span of a level-`k` admissible word that fuses at some phase of `q'` (a word is level-`k` admissible when every `k` consecutive entries of it lie in `D_k(M)`, the table of realised `k`-windows), and `k*` is the least `k` with `B_k <= F(M) + q'`" (lines 14-21).
- a2. The rung: "the engine is `{5..37}` in the column coordinate (column `k` is the pair `(6k - 1, 6k + 1)`; gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`), the new gear is `q' = 41`, and `u = 7`, `d = 2u = 14`, so the letters of 41 are `PAD` (a gap `= 0 mod 41`), `UP` (`= 14`), `DOWN` (`= 27`), and the letter floor is `a_L(41) = min(14, 27) = 14`" (lines 27-30).
- a3. The pattern instrument: "a local pattern -- a set `OPEN` of offsets required open and the complementary set `CLOSED` of offsets of `[0, S]` required struck -- is realised in `M` iff there is a choice of `t_g in Z_g`, one per gear, such that (i) no gear strikes any offset of `OPEN` and (ii) every offset of `CLOSED` is struck by some gear" (lines 79-82).
- a4. Offset coordinate of a window: "`g` strikes exactly TWO residue classes of the window, `{t_g, t_g + d_g}` with `d_g = 2u_g mod g` fixed and `t_g = -u_g - x (mod g)` free" (lines 73-75).
- a5. Solvers: "`realised` -- meet in the middle ... the brute-force reference"; "`realised_search` -- exact cover by search ... with a capacity bound" (lines 88-94).
- a6. Certificate: "`ol_witness.py` turns the solver's phase vector back into a column, `x = -(u_g + t_g) (mod g)` for every gear, CRTs it to one integer `x mod P`, and then re-derives the whole window from scratch" (lines 96-99).
- a7. Tables at m37: `D_1(m37)` "75 realised gap values"; `D_2(m37)` "2,053 rows"; `D_3(m37)` "never built ... decided window by window" (lines 122-126).
- a8. The binding word: "`(22, 41, 14, 21)` at phase z = 19, span 98, letters BAD, PAD, UP, BAD and ... its mirror `(21, 14, 41, 22)`" (lines 200-202).

### b. EXACT LAWS

- b1. Closure ladder gates: `F` = 43, 58, 88 at `23 -> 29`, `29 -> 31`, `31 -> 37`, "`loss = 0` and `over0 = 0` at all three rungs", "`L(m37) = 2` equal to the corpus" (lines 53-64). Exact computation.
- b2. Pattern-realisation criterion (lines 72-82), from "By CRT the map `x -> (x mod g)_g` is a bijection from one period onto the product of the `Z_g`". Gates: G1 m23 complete, 35,937 triples, "0 disagreements"; G2 m29 "all 7,184 realised triples certified, 0 missed; 4,000 sampled unrealised triples, 0 false positives"; G3 search solver "7,184 realised, 0 missed; 6,000 sampled unrealised, 0 false positives"; G4 "91, the record reproduced"; G5 "90, the corpus `F_2(m37) = 90`" (lines 110-114).
- b3. `D_1(m37)`: "75 realised gap values | 1 .. 72 complete, then 77, 85, 88 (73-76, 78-84, 86, 87 are absent)" (line 124); letters of 41 among them "`UP = 14, 55`, `DOWN = 27, 68`, `PAD = 41`. The second pad, 82, is not a realised gap of m37" (lines 128-129).
- b4. "`B_1 = 299`, `B_2 = 161`" recomputed, maximum at `J = J_max = 4` at both levels (lines 136-143); `B_2` binding word "`(35, 41, 27, 58)` at phase z = 20" (line 147).
- b5. "`Q*_3(m37; 41) = 90`, with the witness `(28, 14, 48)`"; "654 words of span above 89, every one decided ... NOTHING above 90 is realised" (lines 174-180).
- b6. "The `J = 4` term at level 3 is 98" (line 198); "`B_3(m37; 41) = max(88, 90, 90, 98) = 98`"; "`B_3 = 98 <= 129`. The margin `budget - B_3` is 31" (lines 206-208). "1,624 words tested, 148 distinct triples decided (22 of them realised)" (line 195).
- b7. "`B_1 >= B_2 >= B_3 >= B_4`: 299, 161, 98, 91" (line 212); `Q*_4 = 91`: "`(21, 14, 41, 15)` at phase z = 20, realised" (line 248); "`Q*_J(m37; 41) = 88, 90, 90, 91` at `J = 1..4`" (line 295).
- b8. "`k*(m37; 41) = 3 = L(m37) + 1 = J_max - 1`. The order law's out-of-sample prediction is CONFIRMED, exactly" (lines 292-293).
- b9. The law's halves after this rung: "`B_{L+1} <= F(M) + q'` at 10 of 10 computable rungs (`5 -> 7 .. 37 -> 41`), margins 3, 6, 9, 7, 7, 13, 3, 16, 7, 31"; "`B_L > F(M) + q'` at 7 of 7 rungs from `13 -> 17` up"; "`k* = L + 1` at 7 of 7 decisive rungs, 0 exceptions"; "The binding term is the deepest fusion `J = J_max` at 8 of 8 rungs" (lines 300-306). Measured.
- b10. Census of middles: "Of those 36 pairs, `D_2(m37)` contains exactly seven" - `(14, 41)`, `(41, 14)` 1,525 each; `(27, 27)` 662 (illegal); `(14, 55)`, `(55, 14)` 3 each (illegal); `(27, 41)`, `(41, 27)` 1 each (lines 266-275); "exactly four legal middles" (line 277).
- b11. "The 4-word itself is NOT realised in m37" (line 241); its two triples are realised with certified columns 957,039,832,745 and 1,060,887,849,347 (lines 234-239).

### c. UNEXPLAINED REGULARITIES

- c1. "`k* = L + 1` at 7 of 7 decisive rungs, 0 exceptions" (line 303); "`B_{L+1} <= F(M) + q'` at 10 of 10 computable rungs" (line 300). Measured; "the lemma of 6.3(ii) is still open" (line 317).
- c2. "The binding term is the deepest fusion `J = J_max` at 8 of 8 rungs" (line 306).
- c3. The gaps of `D_1(m37)`: "1 .. 72 complete, then 77, 85, 88 (73-76, 78-84, 86, 87 are absent)" (line 124). No mechanism given.
- c4. Absent middles: "The cheapest legal letter pair, `(14, 27)` of sum 41 ..., is not a realised 2-window of m37 at all, and neither is any pair involving 68; the second pad, 82, is not even a realised gap value" (lines 279-281). Stated as "a census" (line 265); no mechanism for the absences.
- c5. "the overshoot is one substitution, in one slot ... the same three gaps, at the same phase, with the closing flank 15 instead of 22" (lines 246-250).
- c6. "the largest margin on the ladder, at the rung whose record slack (38) is also the largest" (lines 309-310).
- c7. "the relaxation is strictly larger than the machine at this rung, as at 4 of the 6 earlier decisive rungs" (lines 211-212).
- c8. Multiplicities of the legal middles: 1,525 each for `(14, 41)`, `(41, 14)`; "two of the four occur at a single opening of m37 apiece" (lines 272-278).

### d. OWNER'S WORDS

none. The document cites "the whole-tree review" (`tree_review.md`, lines 3-5), "the review priced that" (line 68) and "the review's estimate of an hour and 3 GB" (line 336); the review's author is not named.

### e. CLOSINGS

- e1. Decided by exact computation (not a refutation): the rung left undecided in monotone_functional.md 4.5 - "`k*(m37; 41) = 3` ... CONFIRMED, exactly" (lines 292-293).
- e2. (i) The level-2 binding word at level 3: "`(35, 41, 27)` of span 103 and `(41, 27, 58)` of span 126. Both are put to the instrument and both come back NOT realised -- as they had to be, since the corpus row `F_3(m37) = 97` ... makes 103 and 126 impossible spans for a realised 3-window" (lines 150-153).
- e3. (i) `J = 3` term: "The widest candidate, `(58, 27, 58)` of span 143, is not realised; nor is any other above 90" (lines 184-185).
- e4. Dropped with a stated reason: "`ol_b3.py`, which computes the whole `B_3` table in one pass, was left behind by its own descending scan on the reference solver and was stopped" (lines 339-341).
- e5. Explicitly not closed: "What the rung does NOT do is close the item. `L` is still uncapped (gate item 1), and the lemma of 6.3(ii) is still open" (lines 316-317).

### f. LOOSE ENDS

(Judged within this document; document 8, order_law_beyond_41.md, continues the ladder.)

- f1. "`L` is still uncapped (gate item 1), and the lemma of 6.3(ii) is still open" (lines 316-317).
- f2. "the smallest instance of the lemma at this rung, written out: `(21, 14, 41)` and `(14, 41, 22)` are realised 3-windows of m37 ... Then `21 + 14 + 41 + 22 = 98 <= 88 + 41 = 129`" (lines 317-322). Written out, not attacked here.
- f3. `D_3(m37)` "never built"; "200 distinct triples occur in the 4-words that could beat 98, of which 148 were put to the instrument before the answer was settled" (line 126).
- f4. Outputs "untracked" (lines 8, 354).

### g. CONSTRUCTION ARGUMENTS

- g1. Pattern instrument: "Gear `g` strikes column `k` iff `k = +-u_g (mod g)`. Read that in the OFFSET coordinate of a window starting at column `x`: offset `o` is struck by `g` iff `o = +-u_g - x (mod g)`, i.e. `g` strikes exactly TWO residue classes of the window ... By CRT the map `x -> (x mod g)_g` is a bijection from one period onto the product of the `Z_g`, so as `x` runs over the period the vector `(t_g)_g` runs over every combination, independently. Hence a local pattern ... is realised in `M` iff there is a choice of `t_g in Z_g`" (lines 72-82). "Condition (i) is independent gear by gear (it deletes at most `2|OPEN|` phases of each); condition (ii) is a covering problem on at most `S + 1` offsets and ten gears" (lines 84-85). Does not stop: used as the instrument.
- g2. "At level 3 the terms `J <= 3` are not relaxed at all -- a level-3 admissible word of length at most 3 IS a realised window -- so only the `J = 4` term is relaxed, and its relaxation is one de Bruijn step" (lines 159-161).
- g3. "Level 2 lets a word be assembled from pairs that never sit in one window; level 3 does not, and that is the whole difference between 161 and 98" (lines 153-154).
- g4. "a realised fusing 4-window of span 98 would make `F(41) >= 98`, and `F(41) = 91`. So the binding word is exactly what the relaxation is for -- two windows the machine does contain, overlapping in a way it never realises" (lines 242-244).
- g5. Middles: "The middles of a 4-fusion are two adjacent letters, so they must be an adjacent pair of `D_2(m37)` drawn from the letters `{14, 55}` (UP), `{27, 68}` (DOWN), `{41, 82}` (PAD) ... The engine does not offer this rung a cheap middle at any price, and `B_3 = 98` is the widest flank pair the machine will hang on the one middle it does offer" (lines 265-283). Stops at lines 316-317: "the lemma of 6.3(ii) is still open."
- g6. Hand check of legality: "the two flanks are BAD and the two middles are letters -- `14` is an UP and `41` is a PAD, and UP followed by PAD is legal (pads are transparent, and no two equal non-zero letters are adjacent)" (lines 227-229).

---

## 8. research/proof/order_law_beyond_41.md (lines 1-875, whole file)

Title (line 1): "The order law out of sample beyond 41: 41 -> 43, 43 -> 47, 47 -> 53, 53 -> 59". "Child of node 4.i.b.ii ... and of `research/proof/order_law_37_41.md`" (lines 3-4). "Result, up front: the order law is FALSE" (line 18). Sections: 1 pre-registered (27-91), 2 setup (95-233), 3 gates (237-266), 4 results (270-585), 5 mechanism (589-697), 6 what is new (701-747), 7 verdict (751-785), 8 dead ends (789-820), 9 remaining open items (824-875).

### a. OBJECTS

- a1. The law under test: "`k*(M; q') = L(M) + 1 = J_max - 1`, where `B_k(M; q')` is the widest span of a level-`k` admissible word that fuses at some phase of `q'` ..., `L(M)` is the longest realised legal letter word with respect to `q'`, `J_max = L + 2`, and `k*` is the least `k` with `B_k <= F(M) + q'`" (lines 35-40).
- a2. The covering instrument: "a pattern -- offsets `OPEN` required open, the complementary offsets of `[0, S]` required struck -- is realised in `M` iff there is a choice of `t_g in Z_g`, one per gear, with (i) no gear striking any offset of `OPEN` and (ii) every offset outside `OPEN` struck by some gear" (lines 103-105).
- a3. Depth-2 dictionary from the instrument: "`D_1(M) = { v <= F(M) : the 1-window of span v is realisable }`", "`D_2(M) = { (a, b), a+b <= C : the 2-window is realisable }, C = F(M + q')`" (lines 118-119).
- a4. Deletion-ladder cap: "`F_2(M) <= F(M + q')` (the deletion-ladder cap ...)" (lines 77-79); "`F_j(M) <= F(M + the next j-1 primes)` is the deletion ladder (docs/proofs/07, proved)" (lines 207-208).
- a5. The rungs' letters: "`u = 6^{-1} mod q'`, `d = 2u mod q'`, letters `PAD` (`= 0`), `UP` (`= +d`), `DOWN` (`= -d`), letter floor `a_L = min(d, q' - d)`" with the table of letters at most `F(M)` (lines 170-180).
- a6. Legality as a state rule: "the struck class starts at `0` or `d`, a PAD keeps it, an UP takes `0 -> d`, a DOWN takes `d -> 0`, so no two equal nonzero letters are adjacent and pads are transparent" (lines 219-220).
- a7. `PSORD`: "The bare-word cap (docs/proofs/12, kernel-checked) says `L_bare(M) <= PSORD(q' mod 210)`, and `PSORD` takes only the values 1, 2, 3, 5 over the 48 classes" (lines 357-359).
- a8. A lap: "`98 = 59 + 39` -- a DOWN carrying one extra lap of `q'`, which is how a word longer than the bare cap is bought without a PAD" (lines 372-373).
- a9. The certifier: "re-runs the covering search so that it returns the PHASE `t_g` of every gear instead of a boolean, then uses `t_g = (-u_g - x) mod g` and CRT to turn the phase vector into an explicit COLUMN `x` of the machine, and verifies the window there directly against the strike rule" (lines 417-421).
- a10. Flank quantities: "`m` is the span of the realised legal `L`-word in the middle, `A = m + a` is the widest realised `(L+1)`-window ENDING in that middle and `C = m + c` the widest realised `(L+1)`-window BEGINNING with it" (lines 629-631).
- a11. Overshoot and slack: "overshoot `B_3 - F(m47)`", "slack `(F(m43) + 47) - F(m47)`" (lines 497-498); "law `overshoot <= slack`" (line 664).
- a12. Gate scan: "a bounded column range of the machine `{5..y}` is sieved directly in the anchored column coordinate, and every window that OCCURS in that range is put to the instrument" (lines 239-241).
- a13. Soft verdicts / deferred words: "a word with a deferred 3-subwindow is skipped" (line 569); "a pair whose refutation costs more than the soft budget" (line 290).
- a14. The record table `F(y)`, y = 5..59: 2, 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 (lines 72-74).

### b. EXACT LAWS

- b1. G0: instrument vs ladder at m37 - `|D_1(m37)|` 75 "identical", absent values identical, `|D_2(m37)|` 2,053 "identical", "mirror-asymmetric rows of `D_2` ... 0 of 2,053" (lines 135-142). "The depth-2 dictionary of m37 is a property of the gears, not of the ladder" (lines 145-146).
- b2. G0b: the rung `37 -> 41` recomputed, every row "identical" (`L` = 2, `B_2` = 161, `B_3` = 98, `Q*_J` = 88, 90, 90, 91, `k*` = 3) (lines 153-163).
- b3. Gates at the new engines: "95,204 windows checked across the four new engines, 0 disagreements" (line 255); table lines 248-253 (150,000,000 columns per engine).
- b4. Instrument cost (measured): "A NO verdict is an exhaustive refutation, and its cost is governed by how many offsets the pattern holds OPEN" (lines 188-190); table lines 192-197.
- b5. `3 a_L = q' -+ 1` at every rung, "the real-teeth identity of `alignment-rules.md`" (lines 182-183).
- b6. `41 -> 43`: "`D_1(m41)` ... 88 realised gap values, max 91 = `F(41)` ... with exactly three absent values below it, 84, 87 and 89" (lines 274-276); "`L(m41) = 2`" (line 278); "`B_2 >= 176` ... `k* >= 3` is PROVED ... `176 <= B_2 <= 206`" (lines 288-291); "`B_3 = 118` exactly, and `118 <= 134`: the law's first half holds with margin 16" (line 293); binding word "`(28, 14, 43, 33)` at phase z = 1, span 118" not realised (lines 299-304).
- b7. `41 -> 43` record gate: "`Q*_J(m41; 43) = 91, 103, 103, 100` at J = 1, 2, 3, 4; `max_J Q*_J = 103 = F(43)`, the certified record. GATE PASSED" (lines 308-309); "`Q*_2 = 103 = F_2(m41)`" (line 316).
- b8. Merge depths: "`L = 2, 2, 4, 3` at m41, m43, m47, m53" (line 91); table lines 343-349, each "with the complete refutation at length `L + 1`"; counts "m43 `6/1, 15/4, 41/0`; m47 `6/1, 15/9, 41/8, 97/2, 247/0`; m53 `7/1, 19/7, 59/1, 169/0`" (lines 352-353).
- b9. Bare-word cap (cited): "`L_bare(M) <= PSORD(q' mod 210)`" (docs/proofs/12, kernel-checked); "`53` is one of the six classes with `PSORD = 5` (the others are 37, 83, 127, 157, 173), while `41, 43, 47` all sit in the `PSORD = 1` row" (lines 357-360); "`PSORD(59) = 2`" (line 371).
- b10. Identity (proved in the document): "`B_k(M; q') = max( F(M + q'), the relaxed terms J = k+1 .. J_max )`, exactly" with proof (lines 380-386); confirmed at `37 -> 41` "in 170 s instead of 523" (lines 391-393).
- b11. "Subadditivity of the window records. If `(g_1, ..., g_j)` is realised then so are `(g_1..g_a)` and `(g_{a+1}..g_j)`, hence `F_j(M) <= F_a(M) + F_b(M)` for every `a + b = j`" (lines 398-399); cap table lines 403-408.
- b12. Certifier gate: m11, m13, m17 full-period sieve "in BOTH directions", disagreements 0 (lines 423-431).
- b13. `43 -> 47`: "`L(m43) = 2`, witness `(16, 47)`" (line 441); "`B_2 >= 213`, attained by `(56, 47, 31, 79)` at phase 7 ... `k* >= 3` is PROVED" (lines 451-454); "`B_3 = 153` exactly, and `153 > 150`: the law's first half is REFUTED, margin -3" (line 457); binding word "`(45, 16, 47, 45)` at phase z = 2 ... tie: `(45, 47, 16, 45)`"; triples at columns 1,669,802,076,752,677 and 1,103,716,997,185,117 (lines 461-467); audit "of the 74,873 fusing 4-words, 41,405 have span above 153, and 0 of them are level-3 admissible, with 0 undecided" (lines 477-478).
- b14. `43 -> 47`: "`k* = 4`, not 3 ... `B_4 = max_J Q*_J = F(m47) = 118 <= 150`" (lines 480-482); record gate "`(2, 31, 85)` at phase 14, J = 3, realised at column 2,161,962,392,309,550 of m43" (line 487); "overshoot ... 35", "slack ... 32", "35 > 32" (lines 497-498).
- b15. `47 -> 53`: "`L(m47) = 4`, witness `(18, 35, 18, 35)`" (line 507); "`B_4 >= 198`, attained by `(40, 35, 18, 35, 18, 52)` at phase 31 ... `k* >= 5` is PROVED" (lines 517-521); "`B_5 = 145` exactly, and `145 <= 171`: the law's first half holds with margin 26" (line 523); audit "621,575 of the 623,871 fusing 6-words above 145, 0 of them level-5 admissible, 0 undecided" (line 526); "`B_5 = F(m53) = 145`: the relaxation is EXACTLY the machine" (line 541); "`k* = 5 = L + 1`" (line 548).
- b16. `47 -> 53`: relaxed `J = 6` term 138, word "`(15, 35, 18, 35, 18, 17)` at phase 3 ... realised at column 49,446,827,490,946,762 of m47"; record term "`(70, 35, 18, 22)` at phase 1, span 145 = F(m53), realised at column 82,799,441,296,736,535" (lines 531-537).
- b17. `53 -> 59` (partial): "`L(m53) = 3`, witness `(20, 98, 20)`" (line 558); "`B_3 = B_L`, `J = 4` term `>= 203`, word `(68, 39, 20, 76)` at phase 11 | LOWER BOUND"; spans 205 to 215 "14,487 fusing 4-words ..., no level-3 admissible word found in any of them | soft verdicts"; `B_4` "RUNNING" (lines 566-570).
- b18. "The flank identity: `B_{L+1} = A + C - m`": "The deepest term of `B_{L+1}` is `A + C - m = m + a + c`" (lines 622-630); measured at three rungs "57 + 28 + 33 = 118", "63 + 45 + 45 = 153", "106 + 15 + 17 = 138" with wider flanks refuted (lines 639-641). Status: measured exactly at three rungs; "it is not proved" (line 859).
- b19. Overshoot / slack table: overshoot 7, 15, 35, 0 against slack 38, 31, 32, 26 at `37 -> 41 .. 47 -> 53` (lines 664-669); "The budget inequality `F(M + q') <= F(M) + q'` is true at all four" (line 671).
- b20. P4 status: "it held at 10 of 11 rungs and fails at `47 -> 53`" (lines 695-696).
- b21. "`k* <= J_max`, which is true at all five rungs" and "`B_{J_max} = F(M + q')` identically" (lines 783-784, 844).
- b22. Cross-lane agreement (node 4.i.b.ii.c, `fusion_lemma.md`): "`R(m41; 43) = 118 = B_3 <= 134`, `L(m41) = 2` with five maximal words, and `P(43, 43) = 5` ... Every number agrees" (lines 329-333).

### c. UNEXPLAINED REGULARITIES

- c1. The flank identity holds exactly at 3 of 3 rungs: "the fusion condition costs nothing, the widest flanks the engine allows are attainable together, and the deepest term is their sum" (lines 643-644); "it is not proved that the widest left flank and the widest right flank can always be taken together" (lines 859-861).
- c2. "Three rungs, three identical shapes": binding word BAD, tooth-step, PAD, BAD at `37 -> 41`, `41 -> 43`, `43 -> 47` (lines 593-598, 614-618).
- c3. "Why is `a = c = 45` at m43 and `a != c` at m41? ... the equality is not forced" (lines 871-873).
- c4. "The budget's own slack sits near 30 and does not grow" (lines 779-780): 38, 31, 32, 26.
- c5. Every realised legal length-2 word of m41 contains a PAD: "the five it realises are `(14,43), (43,14), (29,43), (43,29), (43,43)` ... The alphabet's cheapest legal pair `(14, 29)` ... is not a realised 2-window of m41 at all" (lines 602-605). The same at m37 (document 7).
- c6. `D_1(m41)`: "exactly three absent values below it, 84, 87 and 89" (line 276). No mechanism given.
- c7. Realised counts among legal words: "Exactly one of the 59 legal length-3 words is realised" at m53 (line 373); "2 of the 351 fusing words of span 118 are realised" (line 489); "2 of the 674 fusing words of span 145 are realised" (line 539).
- c8. `53 -> 59`: "the best word found so far is INSIDE the budget by 1, and the eleven span levels immediately above the budget -- 14,477 fusing 4-words -- have produced nothing" (lines 580-581; the same count is written "14,487" at lines 569 and 852).
- c9. "the record's argmax and the relaxation's argmax come apart" at `41 -> 43` and, the other way, at `47 -> 53` (lines 691-694).
- c10. "The two failures are opposite in kind": overshoot 35 with `L = 2`, overshoot 0 with `L = 4` (lines 677-680). Section 5.3 gives an account in words; open item 4 leaves the depth question open (lines 864-870).
- c11. `L(m47) = 4` attains the bare cap ("the cap predicted where it could happen before it was measured", line 364); `L(m53) = 3` with `PSORD(59) = 2` (lines 370-371).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. (i) The order law `k* = L + 1`: "REFUTED ... fails at `43 -> 47`, where `B_{L+1} = 153` against a budget of 150 and `k* = L + 2 = J_max = 4`" (lines 753-754); instance "`(45, 16, 47, 45)` at phase 2 of 47, and the two triples that carry it occur at columns 1,669,802,076,752,677 and 1,103,716,997,185,117 of m43" (lines 20-22). "the route `F(M + q') <= B_{L+1} <= F(M) + q'` is closed at its upper half" (lines 755-756); "`B_{L+1}` cannot be the monotone functional" (line 674).
- e2. (i) P4 (binding term is `J = J_max`): "REFUTED at `47 -> 53`: `B_5`'s maximum is the RECORD term at `J = 4 < J_max = 6`" (line 88); word `(70, 35, 18, 22)` (line 537).
- e3. (i) P6 (strictness): "REFUTED at `47 -> 53`: `B_5 = 145 = F(m53)` exactly" (line 90).
- e4. (iii) "Root question in disguise. `k* <= J_max`. True at all five rungs, but `B_{J_max} = F(M + q')` identically, so the statement IS the budget inequality `F(M + q') <= F(M) + q'`. Not a route; do not open it as one" (lines 842-845); "vacuous as a route" (line 784).
- e5. (iv)-type heading "Measurement with no structural content": "The exact `Q*_J` rows at `43 -> 47` and `47 -> 53` ... Expensive (8) and not load-bearing"; "The exact value of `B_L` at `41 -> 43`, `43 -> 47`, `47 -> 53`" (lines 835-840).
- e6. Dropped, cost reason: "Tabulating `D_2(M)` above m37 is dead. 2,537 candidate pairs at m41, each NO costing 30-70 s ... The run was abandoned" (lines 791-793).
- e7. (ii) "Computing the exact `Q*_J` row for `J <= k` is dead as a means to `B_k` -- the identity of 4.3 shows those terms can never bind" (lines 795-796).
- e8. Dropped, cost reason: "The exact `Q*_J` row is dead as a gate above m41 too ... stalled in the exact `J = 2` scan ... for six and four hours with no further output, their worker pools dead. Both were stopped" (lines 798-801).
- e9. Dropped, cost reason: "The meet-in-the-middle reference solver is unusable above ten gears ... did not return in 10 minutes on a single word" (lines 804-806).
- e10. Dropped, cost reason: "The ascending witness hunt is the wrong tool at `k = 2` ... a single span level cost over 600 s at m43; the attempt was abandoned" (lines 811-814).
- e11. Label used for the cost: "the expensive object is the WIDE, THIN pattern -- exactly the Jacobsthal question itself" (line 199); "the Jacobsthal-shaped question (wide, thin) is the expensive one" (line 740).
- e12. Stated open rather than closed: "The exact value of `B_L` above m37 is open, and does not matter -- except once" (lines 816-820).

### f. LOOSE ENDS

(Judged within this document; it is the last document of the lane.)

- f1. "`B_3(m53; 59)` against 204. Exact statement: is there a fusing 4- or 5-word of m53 with span above 204, all of whose 3-subwindows are realised 3-windows of m53? ... A NO here makes `k* <= L` at this rung and the law fails on BOTH sides of `47 -> 53`" (lines 849-854); scorecard P2 "OPEN at `53 -> 59`" (line 86).
- f2. "`B_4(m53; 59)` and `k*(m53; 59)`. The `k = 4`, `J = 5` descending scan runs from span 436 downwards and had reached span 409 when this document was written" (lines 855-858); resume commands at lines 572-576.
- f3. "Is the flank identity a theorem? ... Attack: the fusion condition at `J = L + 2` is a statement about `z` modulo `q'` only, so it is a finite check per middle; prove it, or find the rung where the flanks cannot be combined" (lines 859-863).
- f4. "Which depth repairs the law? ... Exact question: is there a function `k(M)` computable from the engine, with `B_{k(M)} <= F(M) + q'` at every rung and `k(M) < J_max` at infinitely many? Attack: measure `B_k` for all `k` from `L` to `J_max` at the five rungs and look at where each row crosses the budget" (lines 864-870).
- f5. "Why is `a = c = 45` at m43 and `a != c` at m41? ... Only the maxima and the refuted counts are on disk so far" (lines 871-875).
- f6. Exact values of `B_L` not determined: `176 <= B_2 <= 206` at `41 -> 43` (lines 289-291); `B_2 >= 213` at `43 -> 47` (lines 455-456); `B_4 >= 198` at `47 -> 53` (line 517).
- f7. "The FULL `Q*_J` row was not computed" at `43 -> 47` (lines 490-492) and at `47 -> 53` (lines 548-549).
- f8. "`D_1(m43)` was NOT tabulated"; "`F_2(43)` is not on the corpus record exactly" (lines 435-438); "`F(61)` is not on record" (lines 395-396).
- f9. "What survives the refutation, and is worth carrying to the next node": the flank identity, the overshoot/slack reading, the depth mismatch ("Any repaired law has to choose its depth from the engine, not from `q'`"), the certifier (lines 774-785).
- f10. Outputs "untracked" (lines 15-16).

### g. CONSTRUCTION ARGUMENTS

- g1. Instrument at every engine: "gear `g` strikes exactly two residue classes of a window, `{t_g, t_g + d_g}` with `d_g = 2u_g mod g` fixed and `t_g` free and (by CRT) independent across gears ... That statement has no reference to the machine's size. It is therefore an instrument for every engine" (lines 100-108).
- g2. Deletion-ladder cap: "at some phase of `q'` the single interior opening of a 2-window is deleted, so the 2-window's span is an opening-free stretch of `M + q'`" (lines 78-79).
- g3. Mirror: "the mirror `k -> -k` of the strike set (a window is realised iff its reversal is)" (line 121).
- g4. Cost of a NO: "its cost is governed by how many offsets the pattern holds OPEN, because each open offset deletes phases from every gear and so constrains the search" (lines 189-190).
- g5. "`F(M)` is a realised gap (the certified record) and no gap is wider, so `Q*_1 = F(M)` as soon as `F(M)` fuses at some phase" (lines 211-212).
- g6. Merge depth and PSORD: "at `47 -> 53` gears 5 and 7 permit a bare run four long and the machine takes it, and at the three rungs either side they permit one, so the depth-2 words there must spend a PAD ... The jump in `L` is not a property of m47; it is a property of `53 mod 210`" (lines 361-364). The next paragraph: "`PSORD(59) = 2`, so `L_bare(m53) <= 2`; the witness is `UP·DOWN·UP` with `98 = 59 + 39` -- a DOWN carrying one extra lap of `q'`, which is how a word longer than the bare cap is bought without a PAD" (lines 371-373).
- g7. Identity 4.3: "For `J <= k` a level-`k` admissible `J`-word IS a realised window, so that term is the exact `Q*_J`, and `Q*_J <= max_J Q*_J = F(M + q')` by the record law ... And `B_k >= F(M + q')` for every `k`, because the true extremal fusion is realised and hence level-`k` admissible" (lines 382-385).
- g8. Subadditivity: "If `(g_1, ..., g_j)` is realised then so are `(g_1..g_a)` and `(g_{a+1}..g_j)`" (lines 398-399).
- g9. "`J_max = 4`, so at `k = 4` every term has `J <= k` and level-4 admissible means realised: `B_4 = max_J Q*_J = F(m47) = 118 <= 150`" (lines 480-481).
- g10. Flank identity: "The binding term at `J = J_max = L + 2` has exactly two `(L+1)`-subwindows, `w[0..L]` and `w[1..L+1]`, and they overlap in the `L` letters of the middle. So its span is the span of the first plus the span of the second minus the span of the middle, and maximising it means maximising each end independently" (lines 624-627). Stops at lines 859-861: "it is not proved that the widest left flank and the widest right flank can always be taken together (the fusion condition might obstruct at some rung)."
- g11. "A long middle is self-limiting: the same `(L+1)`-window budget has to contain it, so the flanks it can still carry shrink" (lines 652-653).
- g12. Middle of the deepest fusion: "the middle of the deepest fusion is fixed by `L(M)` and by which letter words the engine actually realises, and the relaxation's overshoot is what the flanks add on top. The engine does not offer a cheap middle at any price -- and where it does (m47 ...), `L` jumps and `J_max` jumps with it" (lines 608-612).
- g13. Depth mismatch: "`L` is fixed by `q' mod 210` through `PSORD` (4.2), not by the engine. So the depth at which the relaxation is taken, `k = L + 1`, is set by an arithmetic property of the INCOMING gear, while the thing it has to bound is a property of the engine. When `L` is small the relaxation is taken too shallow: level-3 admissibility constrains only overlapping triples, and the engine is free to hang a 45 on either side of `(16, 47)`. When `L` is large the relaxation at level `L + 1 = 5` is so constrained that the only words that survive it are realised windows ... The order law asks a fixed shallow question of a system whose depth is set elsewhere" (lines 682-689). Stops at open item 4, lines 864-870 ("Which depth repairs the law?").
- g14. `53 -> 59` conditional: "If the deferred words above 203 contain no level-3 admissible word, then `B_3 <= 204`, `k* <= 3 = L`, and the law's SECOND half fails here ... `L(m53) = 3` is one deeper than `L(m43) = 2`, so the relaxation is taken one level deeper and tightens" (lines 581-585). Stops at line 568: "P2 NOT settled".

---

## Cross-document pick-ups inside this lane (as written in the documents)

- monotone_functional.md f1 (the undecided rung `37 -> 41`, lines 588-595) is decided in order_law_37_41.md lines 292-293 (`k* = 3`, "CONFIRMED, exactly").
- The order law of monotone_functional.md 4.3 (lines 521-538) and the survivor `Phi = B_{L+1}` (lines 949-953) are reported "REFUTED" at `43 -> 47` in order_law_beyond_41.md lines 753-756.
- monotone_functional.md f2 (the open lemma, lines 794-796) and f3 (a cap on `L`, gate item 1) are restated as still open in order_law_37_41.md lines 316-317; order_law_beyond_41.md line 661 calls `B_{L+1} - F(M + q')` "the whole content of the lemma of `monotone_functional.md` 6.3(ii)" and reports the rung where the bound fails (line 668).
- The band observation of monotone_functional.md (extremal chains pay the letter floor, lines 888-895) is contrasted in order_law_37_41.md lines 261-265 ("it is not where it came from at `29 -> 31`").
- neighbour_profile.md and monotone_functional.md both use the run `(18, 10, 30)` of m29, span 58 (neighbour_profile.md lines 129-130; monotone_functional.md lines 116, 878).

## Item counts

| document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1 mirror_runs_2026-09-25.md | 30 | 32 | 10 | 0 | 16 | 18 | 12 |
| 2 monotone_functional.md | 21 | 23 | 13 | 3 | 15 | 7 | 13 |
| 3 neighbour_profile.md | 15 | 15 | 9 | 2 | 14 | 7 | 8 |
| 4 next_gap_closed_form.md | 8 | 7 | 0 | 0 | 3 | 2 | 4 |
| 5 nth_prime_closed_form.md | 6 | 6 | 0 | 1 | 5 | 2 | 2 |
| 6 opening_alignment.md | 14 | 14 | 11 | 6 | 12 | 7 | 12 |
| 7 order_law_37_41.md | 8 | 11 | 8 | 0 | 5 | 4 | 6 |
| 8 order_law_beyond_41.md | 14 | 22 | 11 | 0 | 12 | 10 | 14 |
| total | 116 | 130 | 62 | 12 | 82 | 57 | 71 |

Notes on the d column: document 3's two items are attributed in the source to "the manager" or to an unnamed poser, not to the owner; document 5's item is "the project's rule"; document 6's d6 is attributed to "the manager"; document 2's d3 is "the brief". Items the source attributes to the owner by name: document 2 d1, d2; document 6 d1-d5.

LANE 13 COMPLETE
