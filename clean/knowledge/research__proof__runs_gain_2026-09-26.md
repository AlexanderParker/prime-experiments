# research/proof/runs_gain_2026-09-26.md

## Objects

- a1. `def Acts (g j : ℕ) : Prop := g ^ 2 ≤ 30 * j + 1` (L17).
- a2. Mirror: "mirrorM q = primorial q / 30, mirrorLo q d = (M − d)/2 (this is s), mirrorHi q d = (M + d)/2 (this is s')" (L36).
- a3. "P j = Nat.minFac(900j²−1), the global RangeLine.P from RangeRegion" (L85).
- a4. The copy window of `range_copy_iff`: `j` with `1 ≤ j ∧ q < 30j−1 ∧ 30j+1 ≤ primorial q` (L88); "The window excludes copies at or below q" (L97).
- a5. One-gear N-run: "x + R, with offsets 0 = R[0] < … < R[−1] = r_N, is a one-gear N-run of gear G at machine q iff" the four conditions of formula (1) (L114-118); equivalently "the set of q-survivors inside a stretch [x, x+r] struck by (7..q)+{G}, with survivors at both ends, 1 ≤ x, x + r ≤ M − 1 and G² ≤ 30x + 1" (L159).
- a6. Lane: the copies `x + c + kG`; teeth "{i ≡ 0 or ±t_G (mod G)}" (L115, L120).
- a7. `f(K)` and `K(n)`: "With K = 7a + r, at most f(K) = K − 2a − max(0, r − 5) of any K consecutive same-class teeth escape gear 7. The least K with f(K) ≥ n is K(n) = n + 2⌊(n−1)/5⌋" (L122).
- a8. Consecutive-teeth run (L122-124).
- a9. Ladder objects: `H = h(q+{G}) ≤ h2(G)`; comb `c_g(L) = 2⌊L/g⌋ + min(L mod g, 1) + [L mod g > σ_g]`; least span `τ_g(N) = ⌊(N−1)/2⌋·g + [N even]·σ_g` (L126-130).
- a10. `h2(q)`: "the longest stretch of copies all struck by 7..q" (L164).
- a11. `B_1(q)`: "One gear on consecutive survivors" (L109); values L171, L200.
- a12. Relaxed class vs placed run: "placement: whether the class mod M·G lands in [1, M−1]" (L219); "The relaxed maximum" (L197).
- a13. Band `B = {h prime : ρ < h² < 2ρ} = primes in (Q, Q*], where Q* is the largest prime ≤ √(q#)` (L245).
- a14. `G_q = Gain_q ∩ S_Q = {j ∈ [(M+1)/2, M−1] : gcd(900j²−1, Q#/30) = 1 < gcd(900j²−1, ∏_{h∈B} h)} = (S_Q \ S_{Q*}) ∩ high` (L246-248); `Gain_full` "the same, with the condition imposed only for 7 ≤ p ≤ q" (L250).
- a15. Pair form: `G_q = ⋃_{h∈B, ε=±1} {(hc−ε)/30 : c prime, h ≤ c ≤ (q#−29)/h, c ≡ εh⁻¹ (mod 30), c ≢ 0 and c ≢ 2εh⁻¹ (mod p) for 7 ≤ p ≤ Q}` (L249); d-form `d = (hc−ε)/15 − M` (L251).
- a16. Reflection `R: j ↦ M − j` (L256).
- a17. Tooth cofactor and `κ_g`: "15σ_g = κg ± 1, κ = 1, 2, 4, 7 by g mod 30" (L259, L299).
- a18. Mirror trichotomy cases (a), (b), (c) for the mirror `x` of a `G_q` copy (L330-333).
- a19. Shared-class band gear: a band gear `h` dividing `q# − 2`, with `c + c* = (q#−2)/h` at odd `d ≡ 0 (mod h)` (L313-314).

## Laws, each with its status

Kernel (all "sorry: none"; "I did not rebuild any Lean", L13; none of the three is in defaultTargets, L12):
- b1. `distance_law`: `g ∣ (y − x) * (225 * (y − x) ^ 2 − 1)` for two copies struck by prime `g ≥ 7`. RangeActPair.lean; "Built RangeActPair (133s)" (L20, L25).
- b2. `acting_pair_law`: `(StrikesCopy g j ∧ StrikesCopy g (j + D) ∧ Acts g j) ↔ (g ∣ 225 * D ^ 2 − 1 ∧ g ∣ 2 * j + D ∧ g ∣ 900 * j ^ 2 − 1 ∧ Acts g j)` (L21). Reviewer: "faithful"; "g ∣ 900j²−1 is implied by the other two conjuncts, and the backward proof never uses it" (L28-30).
- b4. RangeMirror.lean, 22 theorems (L39-70): `legs_sum`, `legs_diff` (L52-53); `shared_striker_cases`, `shared_striker` ("g∣Q−2 ∨ g∣Q ∨ g∣Q+2. Any g."), `shared_striker_off`, `strikesCopy_iff_leg`, `shared_striker_copy(_off)`, `shared_striker_above` (L56-61); `height_split : (30s+1)+(30s'+1) = Q+2`, `acts_on_at_most_one (Q+2 < 2g²)` (L64-65); `half_primorial_eq`, `four_leg_product(_nat)` (L68-70). "Built RangeMirror (14s)" (L73).
- b5. RangeWindowForm.lean: `range_copy_iff`, `copy_range_implies_rangeStatement`, `no_copy_blame` (L88-90). "Built RangeWindowForm (12s)" (L93). Maths lane A:
- b6. A1, run characterisation (formula (1)): "At q=37, exactly one run lands in range: 93761988719 + {0,30,41}, gear 41, maximal." Instance rechecked; residue counts lane-checked (L134-137).
- b7. A2, lane rule (formula (2)): "Proved by hand" (L139).
- b8. A3, gear-7 lane law (formula (3)): "an exact extremal statement on residues, not a density"; rechecked "0 mismatches for K ≤ 60 ... K(n) has 0 mismatches for n ≤ 40"; "921 = (K(4) − 1)·307, which is the span of the q=293 run" (L141-144).
- b9. A4, consecutive-teeth cap (formula (4)): "Consecutive-teeth runs have N ≤ 10. N = 10 forces G ≡ ±1 and T ≡ 0 (mod 7). A single gear p alone caps the run at 2(p − 2)." (L124); single-prime caps rechecked "10, 18, 22, 30, 34, 42 for p = 7..23"; scan of primes 53..20000 lane-checked (L146-150).
- b10. A5, ladder (formula (5)): rechecked 0 mismatches for G in {41,43,47,53,59,97,307}, H = 1..2999; `c_g(L)` and `τ_g(N)` match brute force for every prime g < 200 plus 223, 307 (L152-154); "2G + 1 > h2(G) for every G = 13..53, so no gear ≤ 53 carries a 5-run" (L157).
- b12. A7, `h2(q)` = "4, 5, 7, 12, 18, 25, 31, 38, 49, 59, 69, 86 at q = 11, 13, …, 53"; "The transfer from Jacobsthal's j(q#) is proved"; unbounded growth "rests on a cited Rankin-type bound"; rechecked q = 11..41; "q = 43, 47, 53 are lane-checked only" (L164-169).
- b13. A8, "B_1(37, 41, 43, 47, 53) = 3, 3, 3, 4, 4"; lower-bound instances rechecked; upper bounds "lane-checked only" (L171-182).
- b14. A9, long runs (q = 89, 97, 101, 137, 293), "Rechecked by raw gcd"; "The q=293 run has 7 elements, so no bound B_1(q) ≤ c with c ≤ 6 holds for all q" (L184-193).
- b15. A10: "h(43+{53}) = 66, and τ_53(4) + 1 = 61 ≤ 66, so the ladder does not exclude a 4-run of gear 53 at q=43. Yet no residue class mod M carries one. The relaxed maximum is 3 ... 23 residues each (flagged), and 0 of these land in range." Lane-checked (L197-198).
- b16. A11: "B_1(q) = 2 at q = 11..31, 3 at q = 37, 41, 43, and 4 at q = 47, 53"; q = 11..29 rechecked by full-range brute force with "consecutive survivors share an upper gear G iff G ∣ gcd(225D²−1, 2s+D)"; "The maximum one-gear run is 2 at every q, acting or not. There are 0 one-gear 3-runs."; "q=31 rests on the given run facts" (L200-207).
- b17. Two-gear 5-run at q=37: "2749631283 + {0,9,29,30,41}, with gear 41 striking {0,30,41} and gear 43 striking {9,29}", rechecked (L208). Maths lane B:
- b18. B1: "G_q = S_Q ∩ high ∩ ⋃_{h∈B}{±a_h} = (S_Q \ S_{Q*}) ∩ high. On each leg of a G_q copy, some h ∈ B divides the leg iff the leg is composite, and the cofactor is then prime."; "Revealed_q = Loss_q ∪ ((S_Q ∩ [1, M−1]) \ G_q)"; "PROVED: a high leg in S_Q has every prime factor above √ρ, and legs < q# < ρ^{3/2}"; rechecked q = 7..23, "the leg law has 0 violations" (L263-266); flagged counts table (L269-275).
- b19. B2: "Gain_full = {high j ∈ S_q : some leg divisible by some h ∈ B and by no p ∈ U−}"; rechecked with instances (L277-282).
- b20. B3, pair enumeration: gives exactly `Gain_full` / `G_q`; "c < 2h always"; rechecked q = 7..23, "0 cases with c ≥ 2h" (L284-285).
- b21. B4: "A copy arises from exactly two pairs iff both legs are products of two primes above √ρ. Otherwise it arises from one pair." Rechecked; maximum multiplicity 2 (L287-289).
- b22. B5: "For a composite leg hh' with h ≤ h', h acts, and h' does not act when h' > h. Proved." (L295).
- b23. B6, tooth cofactor law: "For consecutive teeth σ_g apart the cofactor step is 2κ_g, and across g − σ_g it is 30 − 2κ_g. 'Acts iff c ≥ g' holds on teeth. Proved."; κ table 0 violations for all primes 7 ≤ g < 20000; raw tooth scan lane-checked (L298-300).
- b24. B7, repaired band-gear teeth law; "Rechecked: 0 mismatching gears at q = 7..23" (L302-303).
- b25. B8, low band lemma and per-copy equivalences: "On low S_q copies: a U− strike ⇔ not revealed or in Loss, and an acting U− strike ⇔ not revealed. On high S_q copies: a U_q strike ⇔ not revealed." Lane-checked (L308-311).
- b26. B9, shared-class band gear at q=23 (h = 11617): "REPAIRED form: if the low member is in S_q, every prime factor of c* is a U− gear acting on it. Proved."; rechecked "320 odd multiples, 0 failures of either identity, and 0 survivor pairs without an acting U− strike" (L313-316).
- b27. B10, mirror facts and the not-Range equivalences (formulas L252-258): "Lane-checked at q = 7..23. Range holds at q = 7..23, so both sides of each not-Range form are false there." (L320-321).
- b28. B11, mirror acting inequality: "p² + hc ≤ q# + 1 + ε ... and p² + h² < q# + 2 (equality excluded mod 8)"; rechecked 0 violations at q = 7..23 (L323-324).
- b29. B12, three-class rule: "The classes 0, 2εh⁻¹, h⁻¹q#, h⁻¹(q#+2ε) (mod p) are distinct iff p ∤ q# ± 2. Proved." (L326).
- b30. B13, mirror trichotomy: "Exactly one of three cases holds, proved"; tally table (L330-345).
- b31. B14: "The least-copy instances of (9) stand as measured instances only." Lane-checked (L347-354).

## Regularities whose mechanism is open

- c1. A10: the ladder allows a 4-run of gear 53 at q=43, "Yet no residue class mod M carries one" (L197). mechanism: open; "(v) There is no general lemma aligning a relaxed pattern into [1, M−1]" (L236).
- c2. A1 at q=37: patterns (0,11,41) and (0,30,41) "hold for 8 residues mod M each" and "exactly one run lands in range" (L135).
- c3. A11: "The maximum one-gear run is 2 at every q, acting or not. There are 0 one-gear 3-runs" at q = 11..29 (L202).
- c4. A8: at q=47, "113 four-patterns of which only 2 are nonzero, and 252 five-patterns all zero; at q=53, 354 five-patterns all zero" (L182).
- c5. q=53 gear 59: 792 aligned starts on "47156 residues mod M, the other 28 patterns zero, and 97 wider patterns (steps ≤ 118) zero" (L212-215).
- c6. A9: "No run with N ≥ 8 was found" (L232); the longest found is 7 at q=293 (L184).
- c7. B3: "c < 2h always" - rechecked "0 cases with c ≥ 2h" (L284-285); no derivation written in this document.
- c8. B13 tally: "non-acting only" is 1, 0, 1, 0, 1 at q = 11..23 against "acting" 0, 8, 56, 724, 9731 (L339-345).
- c9. B12: the band gears dividing `q# ± 2` are only "13 (q=7) and 11617 (q=23)" (L328).
- c10. Unfinished item 3: "For other band gears the direct and mirror classes are disjoint, and no forced relation was found." (L380).

## Construction arguments

- g1. Lane rule: "Gear p strikes x + c + kG iff k ≡ G⁻¹(u_p − c) or G⁻¹(u_p + t_p − c) (mod p). These are two distinct slots." - "Proved by hand: x + c + kG ≡ ±a_p (mod p), and G is invertible mod p. The two slots differ because a_p ≢ −a_p." (L120, L139). Complete.
- g2. Gear 7 on one lane: "at most f(K) = K − 2a − max(0, r − 5) of any K consecutive same-class teeth escape gear 7 ... So a consecutive-teeth run of N elements has span ≥ (K(⌈N/2⌉) − 1)·G." (L122). Complete for gear 7.
- g3. Consecutive-teeth cap: "Consecutive-teeth runs have N ≤ 10 ... A single gear p alone caps the run at 2(p − 2)." (L124).
- g4. Ladder: "N ≤ 2⌊(H−1)/G⌋ + 1 + [(H−1) mod G ≥ σ_G], for N ≤ 10" (L127); "2G + 1 > h2(G) for every G = 13..53, so no gear ≤ 53 carries a 5-run" (L157).
- g5. Placement: "What does work beyond trial division is placement: whether the class mod M·G lands in [1, M−1]. That is what separates relaxed classes from actual runs (A6, A10)." (L219).
- g6. What an unbounded `B_1` would need: "a covering of the G−2 non-tooth lanes with prescribed holes on the two tooth lanes. From N = 11 on, span ≥ 7G is also required." (L232). Not built.
- g7. B1: "a high leg in S_Q has every prime factor above √ρ, and legs < q# < ρ^{3/2}" hence the cofactor of a band factor is prime (L263-265). Proved.
- g8. B5: "For a composite leg hh' with h ≤ h', h acts, and h' does not act when h' > h." (L295). Proved.
- g9. B6: "consecutive teeth σ_g apart differ in cofactor by 2κ_g, and teeth g − σ_g apart by 30 − 2κ_g"; "'Acts iff c ≥ g' holds on teeth" (L259, L298). Proved.
- g10. Kernel mirror: from `legs_sum`/`legs_diff`, a gear striking both mirror copies divides `Q−2`, `Q` or `Q+2` (L52-58); `height_split` with `acts_on_at_most_one (Q+2 < 2g²) : ¬(g² ≤ 30s+1 ∧ g² ≤ 30s'+1)` (L64-65). Proved in kernel.
- g11. B9 repaired: at odd `d ≡ 0 (mod h)`, "c + c* = 19204 and 1 < c* < √ρ"; "if the low member is in S_q, every prime factor of c* is a U− gear acting on it" (L314-315). Proved; "Off S_q, the low member has no U− strike at all at k = 197, 459, ..." (L317).
- g12. B13: the mirror `x` of a `G_q` copy falls in exactly one of (a) no U− strike: revealed, not in Loss; (b) U− strikes, none acting: revealed, in Loss; (c) an acting U− strike: not revealed (L330-333). Proved.
- g13. Acting across the mirror: "(7) and (8)(e) link two copies only through legs(M − j) = q# − legs(j), and the acting test is still made on one copy." (L369).
- g14. Window form: a copy `j` in the window is a twin iff `30j+1 < (P j)^2` (`range_copy_iff`, L88);
- g15. A11's criterion: "consecutive survivors share an upper gear G iff G ∣ gcd(225D²−1, 2s+D)" (L201); kernel counterpart `distance_law` / `acting_pair_law` (L20-21).
---

## The owner's words

None. The document is written in the first person by the assembler ("I recomputed the item myself today", L4) and contains no instruction, idea or prediction attributed to the owner.

## Open leads

- f2. "(i) There is no construction of an N-run for every N, so unboundedness of B_1 is open. It needs a covering of the G−2 non-tooth lanes with prescribed holes on the two tooth lanes. From N = 11 on, span ≥ 7G is also required. No run with N ≥ 8 was found." (L232).
- f3. "(ii) The first q with B_1 ≥ 5 lies in 59..89 and is not pinned down ... Exact B_1 for q ≥ 59 was not computed." (L233).
- f4. "(iii) At q=53 the N=4 search for gears other than 59 was not finished, so the total count of 4-runs is unknown." (L234).
- f5. "(iv) Exact h2(q) for q ≥ 59 is unknown." (L235).
- f7. "(vi) Whether consecutive-teeth runs of length 8–10 occur is open." (L237).
- f9. Lane B 2: "q ≥ 29 was not run." (L379).
- f10. Lane B 3: "Coupling between the direct and the translated placement of U− was found only at the shared class d ≡ 0 of gears dividing q# ∓ 2. For other band gears ... no forced relation was found." (L380).
- f11. Lane B 4: "How band lines spread over S_Q^hi is described only (1 or 2 composite legs per copy). There is no law." (L381).
- f12. Lane B 5: "No Lean for this lane." (L382).
- f13. Items resting on the lane's check only: A1 residue counts (L137); A4 scan (L150); A7 at q = 43, 47, 53 (L169); A8 upper bounds (L182); A10 (L198); B6 raw tooth scan (L300); B8 (L311); B10 (L321); B14 (L354); "q=31 rests on the given run facts" (L207).
- f14. Kernel: "I did not rebuild any Lean" (L13); none of the three libraries is in defaultTargets (L12).
- f15. Data kept outside the repository: "The start values x are in scratchpad/adjb1/inst.py" (L195); the 792 aligned starts "listed in scratchpad/adjb1/al_q53_G59_0-4-59-63.json" (L212); "Lane scripts are in scratchpad/b1/ and scratchpad/adjb1/" (L238).
