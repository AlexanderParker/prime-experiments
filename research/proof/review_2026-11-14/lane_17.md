# Lane 17 reader report (review 2026-11-14)

Files and line ranges in the lane list (`research/proof/review_2026-11-14/lists/lane_17.txt`):

1. `research/proof/range_proof.md` lines 298-822 (the rest of the file belongs to another lane)
2. `research/proof/range_two_paths_2026-09-23.md` lines 1-903 (whole file)
3. `research/proof/reachability.md` lines 1-681 (whole file)

Read status: every line in the lane list was read, in the order listed (range_proof.md 298-822; range_two_paths_2026-09-23.md 1-903; reachability.md 1-681). Nothing in the list was left unread. The chunk boundaries and the per-letter item counts are in the closing block at the end of this file.

Conventions used below. Every item carries the source line number(s) of the document it comes from, written as (L123). Quotes are verbatim. Items are numbered per letter per document (a1, a2, ...; b1, ...). The reader reports what is written and adds nothing.

---

## Document 1: research/proof/range_proof.md, lines 298-822

Sections covered by this range: 4.7 (strategy: twin gears), 4.8 (strategy: chain transfer), 4.9 (where the six stops stand), 4.10 (second round, eight hypotheses A1-A4 and B1-B4, end states, N1-N28), Section 5 (the final theorem), Appendix (kernel modules by lemma). Lemma numbers, section numbers 1.x-4.6 and ledger numbers cited in this range are defined outside the range and were not read.

### a. OBJECTS

- a1. M and ρ at a twin node p (L300): "M = p#/30, ρ = p#/2 + 1".
- a2. Copy M and the Euclid copies (L306): "Copy M has legs p# − 1 and p# + 1"; "the class 0 mod M (the Euclid copies kM, legs k·p# ± 1)".
- a3. The two missed copies c_p and c_{p+2} at a twin node (L308): lower legs "p² + A" and "(p + 2)² + A'", upper legs "≤ (p + 2)² + 30"; "both are range copies of machine p".
- a4. shelf(g) (L310): "shelf(g) = [j_g, j_{g'}) with j_g = ⌈(g² − 1)/30⌉".
- a5. The explicit survivor j₀ (L312): "let j₀ be the residue of 2·30⁻¹ mod M"; a member of a mirror pair whose other member also survives.
- a6. AB_p (L312): "the set AB_p of primes able to delete both members of one pair by themselves".
- a7. (U), the stop of the twin-gears strategy (L316): "there exists an odd d < M = p#/30 with gcd(225d² − 1, M) = 1 such that at least one of lo = (M − d)/2, hi = (M + d)/2 has both legs prime".
- a8. Hand-off chain (L324): "Let 29 = p₀ < p₁ < … < p_k be twin nodes with p_{i+1} + 2 ≤ (p_i)# for all i < k."
- a9. W(s) (L328): "W(s) := ∃ j ≥ 1, s < 30j − 1 ∧ 30j + 1 < (s + 2)² ∧ Surv s j".
- a10. The exception copy (L328): "The exception copy ((s + 2)² − 1)/30 exists ⟺ (s + 2)² ≡ 1 (mod 30) and (s + 2)² − 2 is prime"; "its upper leg is exactly (s + 2)², outside the strict window".
- a11. Rungs, reach, NS (L332): "Every rung of a other than a⁺ is a rung of a⁺"; "the reach can stop only at a node with exactly one rung; "never" is NS".
- a12. (★), the stop of chain transfer (L336): "For every twin node s ≥ 29 there exists a twin node t with s < t and t + 2 ≤ s#."
- a13. The six stops as tabulated (L340-347): S1_s "a survivor of the range with P(j)² > 30j + 1" (L342); (∗) "a prime g ∈ (s, isqrt(s# − 30)] with c_g a twin copy" (L343); mirror stop "a survivor mirror pair not doubly deleted" (L344); contradiction stop (L345); (U) (L346); (★) (L347).
- a14. (∗)⁺_s (L361, L426): "a prime g ∈ [s, isqrt(s# − 30)] with c_g a twin copy ((∗)_s with g = s admitted; (∗)⁺_s ⟺ (∗)_s ∨ c_s twin)".
- a15. E0 (L376): "E0 := {e ≥ 2 : e² − 1 has no prime factor ≥ 7} = {2, 3, 4, 5, 7, 9, 11, 17, 19, 26, 31, 49, 161}".
- a16. The Størmer pairs and the 26-copy family (L377, L381): for e ∈ E0 "exactly one odd d_e with 0 < d_e < M and 15d_e ≡ ±e (mod M)", written "15d_e = ε_e e + k_e M", "c_e := 15 − k_e"; "the 26 copies are Euclid-type numbers inside the range, the range-internal analogue of copy M".
- a17. W_E0(s) (L383, L410): "some e ∈ E0 has lo_e or hi_e a twin copy".
- a18. F_s, X and the class table (L418): "X := isqrt(s# − 30), F_s := {primes g : s ≤ g ≤ X}", with "(b_c, K_c) = (28, 4), (30, 6), (30, 2), (30, 22), (10, 22), (12, 12), (10, 2), (12, 4) for c = 1, 11, 19, 29, 7, 13, 17, 23 (ledger 1.20)".
- a19. Machine clause, fellow clause, fellow killer (L420): "[machine clause] no prime h ∈ [7, s] divides (g² + A_g)(g² + B_g), a property of g mod s#, and [fellow clause] no prime h ∈ (s, g) with K_c h ≤ (g − h)² + b_c divides a leg of c_g".
- a20. The band D_s (L421): "D_s := {s, s + 2} ∪ {g ∈ F_s : (g − s − 2)² + b_c < K_c (s + 2)}".
- a21. g*(s), g_rev(s), H* (L436, L441): "least machine-clear member g*(s) = least revealed member g_rev(s)"; H* := "g*(s) is revealed".
- a22. Range, window, top band (L454): "R_s the range, Win_s := {k : ⌊(s + 1)/30⌋ + 1 ≤ k ≤ ⌊((s + 2)² − 2)/30⌋} the window and T_s := {M − k : k ∈ Win_s} the top band".
- a23. Mirrored stratum and H_mir (L459, L463): "for a prime p ∈ (s, X] with p² ≡ 1 (mod 30) and k_p := (p² − 1)/30: copy k_p has legs p² − 2, p²"; "H_mir(s) := some p as in (v) with s# − p² and s# − p² + 2 prime".
- a24. H_zone (L501, L505): "primes g ∈ [s, s + 2 + √(2s + 6)) with (g − s − 2)² + B_g < 2(s + 2)"; "some gear g ∈ [s, s + 2 + √(2s)) has c_g a twin copy".
- a25. (TB)_s (L509): "some k with ⌊(s + 1)/30⌋ + 1 ≤ k ≤ ⌊((s + 2)² − 2)/30⌋ has no prime p ∈ [7, s] dividing (30(M − k) − 1)(30(M − k) + 1)".
- a26. The shelf of s + 2 and its teeth (L513): "g := s + 2, s″ := nextprime(g) [kernel `nextGear (s + 2)`], d := s″ − g, j_g := ⌈(g² − 1)/30⌉, shelf(g) := {j : j_g ≤ j < j_{s″}}, T_g := {j ∈ shelf(g) : g divides a leg of copy j}, and W_s := {j : ⌊(s + 1)/30⌋ + 1 ≤ j < j_{s″}}"; "the own-shelf teeth" (L519).
- a27. W2(s) (L517): "W2(s) := ∃ j, s < 30j − 1 ∧ 30j + 1 < s″² ∧ j ∉ T_g ∧ Surv s j".
- a28. The {2,3}-machine (L554): "the {2,3}-machine s := the gears 5..s on the columns n = (6n − 1, 6n + 1) [1.2], N := s#/6 = 5M, range R6_s := {n : ⌊(s + 1)/6⌋ + 1 ≤ n ≤ N − 1} (both legs in (s, s#]), mirror n ↔ N − n, pairs lo = (N − d)/2, hi = (N + d)/2 for odd d < N".
- a29. The centre pair and its four legs (L557, L672): "d = 1, columns (N ∓ 1)/2, legs s#/2 − 4, s#/2 − 2 | s#/2 + 2, s#/2 + 4 ≡ 11, 13 | 17, 19 (mod 30), a prime-quadruplet slot"; "L1 = s#/2 − 4, L2 = s#/2 − 2, L3 = s#/2 + 2, L4 = s#/2 + 4".
- a30. Blocks and survivor blocks (L559): "among 30j + {11, 13, 17, 19, 29, 31}"; "a survivor block (all six coprime to s#)".
- a31. Three heads per gear (L560): "for a prime g ≥ 7 the 5-free columns in (g², g² + 31) are exactly three, one per class".
- a32. C0 (L593): "for every twin node s ≥ 29 there exists n with ⌊(s + 1)/6⌋ + 1 ≤ n ≤ s#/6 − 1 such that 6n − 1 and 6n + 1 are both prime".
- a33. H3 and the twin-node shelf (L597): "H3: for every twin node s ≥ 29, writing s + 1 = 6k, there is a prime p with s² ≤ p, p + 2 < (s + 2)² and p + 2 prime"; "the shelf Sh(s) := [6k² − 2k, 6k² + 2k) has exactly 4k = (2s + 2)/3 columns, symmetric about the midpoint 6k²"; "the left end 6k² − 2k has legs (s² − 2, s²)"; near gear "h = s − 2d"; "the near kills land on two parabolas only" (L599).
- a34. H_t and the lifts (L637): "a the predecessor twin node"; "A := a#"; "the k-th lift is the column with legs (kA − t − 2, kA − t); k = 1 is the mirror of t's own column (t, t + 2) in machine a (leg sums A), k = K := t#/A is t's mirror (t# − t − 2, t# − t) in machine t".
- a35. Tracks (L669-670): "the tracks n = 5k + 2 (legs 30k + 11, 30k + 13; class 11) and n = 5k + 3 (legs 30k + 17, 30k + 19; class 17)"; survivor sets T11, T17, "T29 = {k : gcd(900k² − 1, M) = 1}".
- a36. Universal survivor columns and C10 (L674): "the classes 6n ≡ c (mod N) that survive 5..s at every s are exactly the eleven c ∈ {0, ±2, ±3, ±5, ±7, ±17}"; "the ten of C10 := {±2, ±3, ±5, ±7, ±17}".
- a37. W_c(s) (L678): "W_c(s) := (L1 prime ∧ L2 prime) ∨ (L3 prime ∧ L4 prime)".
- a38. T_s and (T) (L719, L721): "T_s := ∃ t, s < t ∧ t + 2 ≤ s# ∧ t prime ∧ (t + 2) prime ∧ t mod 30 ∈ {11, 17}"; "(T) := ∀ twin node s ≥ 29, T_s".
- a39. The three-lift law (L717): "every survivor class r mod M has a twin among its three lifts n ≡ r (mod M), n ≢ ±1 (mod 5)".
- a40. K and the conditional theorem (L780-782): "If K, then there are infinitely many twin primes."; "for every twin node s ≥ 29 (s and s + 2 both prime), the least twin node t above s exists and satisfies t + 2 ≤ s#, the product of the primes at most s."
- a41. The round's lane structure and end-state vocabulary (L372, L725-736): "a hypothesis lane (the statement, its mechanism and its chain to K), a test lane (exact computation of every assertion at bounded ranges) and a prover lane"; states HOLDS, PARTIAL, COLLAPSES, PROVED, NARROWED, REFUTED, PASSED, RESTORED; the tag "[locating]" (L362, L363, L410, L509, L550).

### b. EXACT LAWS

Section 4.7 (twin gears), "For every twin node p ≥ 29" (L300):

- b1. (L302) "Good p ⟺ RangeStatement p; it suffices to produce a twin pair (t, t + 2) with p < t and t + 2 ≤ p#". Status: [Lemma 9, Lemma 10].
- b2. (L304) "(p + 2)² < p# and (2p)² < p#". Status: [Lemma 17(e), (c)], "[argument on the kernel]".
- b3. (L306) Euclid-type numbers: "every prime factor of p# − 1 and of p# + 1 exceeds p"; "every odd prime factor of p# ± 2 exceeds p"; "4 | p# ± 2"; "copy M survives machine p [Lemma 19(c)]; every gear g ≤ p + 2 acts on copy M [Lemma 17(f)]"; "the class 0 mod M ... has no member in the range [4.3 Step 3(b)]". Status: "[argument]". Instance: copy M a twin copy "true at p = 11, false at p = 7, 13, 17, 19, 23, 29, 31, 37, 41, 43 [lane certificate]".
- b4. (L308) Both missed copies lie in the range; "c_g (g = p or p + 2) is a twin copy ⟺ no prime h with 7 ≤ h < g divides a leg; g itself divides neither leg; no prime above g acts on c_g"; "if c_p or c_{p+2} is a twin copy then RangeStatement p [Lemma 15]". Status: "[argument on the kernel]", Lemma 23; "A valid implication for every p; its hypothesis is not established."
- b5. (L310) Twin-gear striker law: "every prime dividing a leg of c_p and a leg of c_{p+2} lies in {11, 29, 31} (p ≡ 29) or {13, 23, 37} (p ≡ 11, 17 mod 30); so for p > 37 every prime ≥ 41 kills at most one of c_p, c_{p+2}". Status: "[paper]", Lemma 26(c); "[checked exactly at every twin node p < 700: 0 violations, lane certificate]".
- b6. (L310) Own-shelf silence: "a gear g with g + 2 prime strikes 0 copies of shelf(g) if g ≡ 17, exactly 1 if g ≡ 11, exactly 2 if g ≡ 29 (mod 30)"; "for a silent twin gear p ≡ 17 a copy of shelf(p) is revealed ⟺ no prime in [7, p) divides a leg". Status: "[paper: `shelves_cofactors_2026-09-23.md` C4, C7; ledger 2B.13]"; "Both (a) and (b) hold for every p".
- b7. (L312) Mirror-pair form and coincidence law: "RangeCopyWindow p ⟺ some survivor pair is not doubly deleted" [Lemma 21(k)]; j₀ survives machine p and is a member of a mirror pair [Lemma 21(j), (f)]; "a prime g > p striking both members divides p# − 2 or p# + 2 [Lemma 21(c)], never a cross pair"; "a prime g > p deleting both members satisfies in addition 15d ≤ ρ − g² and lies in U⁻ [Lemma 21(h)]"; AB_p "is contained in the odd prime factors of (p#/2 − 1)(p#/2 + 1) that are ≤ isqrt(ρ), all of which exceed p"; "Deleted p j ⟺ ¬TwinCopy j [Lemma 21(i)]". Status: "[kernel and argument]". Exact values "[lane certificate]": "AB_7 = {}, AB_11 = {17}, AB_13 = {}, AB_17 = {23, 31, 179}, AB_19 = {29, 109}, AB_23 = {587, 4801}, AB_29 = {3917}, AB_31 = {107, 193, 373, 6121, 19139}".
- b8. (L314) "Consequence (proved for every twin node p ≥ 29): RangeStatement p follows from any one of (i) c_p a twin copy, (ii) c_{p+2} a twin copy, (iii) some survivor mirror pair of machine p with a member that is a twin copy."

Section 4.8 (chain transfer):

- b9. (L322) "K ⟺ RangeAll ⟺ RangeStatement at every prime q ≥ 7; Good s ⟺ RangeStatement s; base Good 29". Status: [Lemmas 9, 10, 6(c)].
- b10. (L324) Hand-off accounting: with the chain of a8, "RangeStatement q for every 7 ≤ q ≤ p_k − 1"; "After k hand-offs the first unserved machine is q = p_k, and it is served ⟺ Good p_k". Status: "[argument on the kernel]", Lemma 5, Lemma 8.
- b11. (L326) "a twin pair above a twin node s has lower leg t ≥ s + 3" [Lemma 26(f)]; "Good s ⟹ RangeStatement s ∧ RangeStatement (s + 1) ∧ RangeStatement (s + 2)". Status: "[argument]".
- b12. (L328) Window law: "for every j ≥ 1 with Surv s j and 30j + 1 < (s + 2)², j is a twin copy" [Lemma 18(f)]; "W(s) ⟹ Good s"; "W(s) ⟺ some twin copy has s < 30j − 1 and 30j + 1 < (s + 2)²"; "no gear above s acts on a window copy"; W(s) says "the two classes 30j ≡ ±1 (mod g) [Lemma 25], g prime in [7, s], do not cover the integers j with ⌊(s + 1)/30⌋ + 1 ≤ j ≤ ⌊((s + 2)² − 2)/30⌋". Status: "[kernel and argument]". Measured: "W(s) is strictly stronger than Good s; it holds at every twin node s ≤ 3000 (ledger 5.1), data not proof."
- b13. (L330) "for every window copy with lower leg > s: Surv s j ⟺ Surv (s + 2) j"; "the window's survivor set is identical for machines s, s + 1, s + 2"; "At a twin node the pair (s, s + 2), read as two gears of the machines just above s, strikes no survivor of machine s below (s + 2)² except its own home copy". Status: "[kernel and argument]", Lemma 18(g); "[Checked as data at the 60 smallest twin nodes, lane certificate; the proof is the argument.]"
- b14. (L332) "¬K ⟺ some twin node t ≥ 41 has no twin in (t, t# − 2] and its predecessor a has t as its only twin in (a, a# − 2]"; "the number of rungs falls by at most one per good step"; "NS ⟹ K, and K ⟹ NS is unproved". Status: [Lemma 14], [Lemma 13(c)].

Section 4.9:

- b15. (L340-347) Relations of the six stops: period "S1_s ⟹ Good s (Lemma 15); converse open"; missed "⟹ S1_s ⟹ Good s; converse open"; mirror "⟺ S1_s"; contradiction "⟺ S1_s, or ⟺ Good s"; twin gears "⟺ S1_s"; chain transfer "⟺ Good s, i.e. K at s".
- b16. (L350) Kernel inventory: "Every range theorem of the 21 modules is an equivalence ..., a partition or periodicity law ..., a conditional whose hypothesis is unproved ..., the anatomy of a hypothetical failure ..., or an existence statement for a struck or deleted copy"; "The only existence statements for a clear copy are `freeClear_gearProd` (copy M, class 0, outside the range) and the finite certificates (`good_29`, `small_cases`, Lemma 28)."
- b17. (L351) The barrier: "with acting dropped, b(j) = lpf(30j − 1) is a total blame on the same gears and classes, so each stop must use acting (g² ≤ 30j + 1)"; "inside the range, on survivors, "strikes and acts" differs from "strikes" exactly at the home copies, i.e. at the twin copies [Lemma 18(d), Lemma 19(f)]". Status: [Lemma 26(a)].
- b18. (L355) Instance data: "Good s at every twin node s ≤ 39,377,242,978" (Lemma 28); "chain(T) over the 388,397 copy twins with j ≤ 10⁷, ledger 5.2"; "the first twin copy above q below q² for primes q ≤ 3000, ledger 5.1"; "the missed-copy chain below 10⁷, ledger 5.2". Status: "are checks, not proofs, and settle no statement quantified over every s."
- b19. (L359-366) Relations of the six second-round stops: "(∗)_s ⟹ (∗)⁺_s ⟹ S1_s ⟹ Good s; converses open"; "W(s) ⟹ S1_s ⟹ Good s"; "W(s) ⟹ W2(s) ⟹ S1_s ⟹ Good s"; "H3_s ⟹ Good s directly (not through S1_s); K ⟹ H3 open; H3 and S1 incomparable as proved"; "H ⟹ S1 ⟹ K (the class-29 sub-family of H suffices)"; "T_s ⟹ Good s; Good s ⟺ S1_s ∨ T_s; T and S1 incomparable as proved".

Section 4.10: the twenty-eight general statements N1-N28 (L743-772). Common status (L740): "each is proved by a prover-lane argument whose kernel names and arithmetic the check lane confirmed; none has been put to independent verifiers or to Lean, and none implies K." Each is listed with the lane test range from 4.10.1-4.10.8.

- b20. N1 (L743; statement L377; A1 Theorem A). For every prime q ≥ 13 and e ∈ E0: unique odd d_e; 1 ≤ k_e ≤ 14; both members range copies and survivors; "the 26 copies are distinct; (c_e, ε_e, k_e) depends on e and M⁻¹ mod 15 only." Tested: "every prime q ∈ [13, 1500] (234 primes, 3042 pairs (q, e)", "0 failures" (L385, L390).
- b21. N2 (L744; L412). "E0 is exactly the set of e ≥ 0 such that for every prime q ≥ 13 some odd d ∈ (0, M_q) has 15d ≡ ±e (mod M_q) and Survives q (mirrorLo q d)"; the 13 values. Status: argument plus "completeness by Lehmer 1964, Theorem 1 (p = 5, n ≤ 3) with the certificate"; "E0 complete to 10⁶" observed (L389). "Completeness enters only in the count 13 and the constant of Theorem C." (L412)
- b22. N3 (L745; L378; A1 Theorem B). A prime g > q dividing a leg of lo and of hi of the pair at d_e "divides 15e + ε_e k_e (g | q# − 2) or 15e − ε_e k_e (g | q# + 2), so g ≤ 15e + 14; for q ≥ 15e + 14 no single prime strikes, a fortiori deletes, both members". Tested q ∈ [13, 1500]: "all pass" (L393); single-gear coincidences "exactly those five for q ≤ 61 ...; one more at q > 61: (151, 17, 241) ...; none for q ∈ (151, 1500]" (L394).
- b23. N4 (L746; L379; A1 Theorem C). "A prime g > q dividing legs of two distinct copies of the 26-copy family divides a nonzero integer of absolute value ≤ 6148, exactly; for q ≥ 6148 under ¬S1_q the 26 blamers are pairwise distinct." Status: argument within-pair, "certificate over the eight classes for the cross-copy case". Tested: "160 events, all pass; largest shared prime 1559 at q = 1459" (L401).
- b24. N5 (L747; L419-420; A2 Σ1, Σ2). Every c_g, g ∈ F_s, is a range copy; "c_g is a twin copy ⟺ no prime of [7, s] divides a leg and no prime h ∈ (s, g) divides a leg"; "no prime ≥ g both strikes and acts on c_g". Kernel names listed L747.
- b25. N6 (L748; L421; A2 Σ3). "On D_s ... no prime of (s, g) divides a leg of c_g, so c_g is a twin copy ⟺ J_g ∈ S_s; and D_s ⊆ [s, s + 2 + √(22(s + 2) − 30)]." Tested "every twin node s ∈ [29, 300000] (2990 nodes)": "0 violations" (L428, L437-439).
- b26. N7 (L749; L455-459; A3 (i)-(v), F1). Mirror "Surv s k ⟺ Surv s (M − k) for 1 ≤ k ≤ M − 1, gear by gear (every q ≥ 5)"; acting floor "a non-twin range survivor k has P(k) ≥ s + 2 and (s + 2)² ≤ 30k + 1"; "some copy of T_s survives ⟺ W(s)"; shared-striker law; mirrored-stratum facts; ""some survivor pair has a member at which its P does not act" ⟺ S1_s". Tested: T1 at 24 nodes to 617 (L467-480), T2 full periods q = 11, 13, 17, 19 with 0 violations (L484-489), T3 strata at s = 29, 41, 59 with 0 failures (L495-499).
- b27. N8 (L750; L514, L519; A4 (a)). "Every prime p > s acting on a copy j with 30j + 1 < nextprime(s + 2)² equals s + 2; for every prime g_k ≥ 7 the acting set of every copy of shelf(g_k) is exactly the primes of [7, g_k]." Tested 231 nodes in [29, 12000): 0 (L527).
- b28. N9 (L751; L515; A4 (b)). Own-shelf teeth T_{s+2} by (s mod 30, d), exact. Tested: "0 mismatches" at 231 nodes (L528-529); "(b) at all 338 twin nodes in [29, 20000), 0 violations" (L548).
- b29. N10 (L752; L516; A4 (c)). "(S_s ∩ W_s) \ T_{s+2} = the twin copies of W_s; hence ¬S1_s ⟹ the classes ±a_p (mod p), p ∈ [7, s], cover W_s \ T_{s+2}". Tested: "0 violations" (L530-531).
- b30. N11 (L753; L517; A4 (d)). "W(s) ⟹ W2(s) ⟹ S1_s ⟹ Good s; the region law on every shelf(g_k)"; "¬S1_s ⟺ [the window (s, (s + 2)²) is covered by [7, s]] ∧ [on every shelf(g_k) with g_k ≤ isqrt(s#) every copy with 30j + 1 ≤ s# has a leg divisible by a prime of [7, g_k]]".
- b31. N12 (L756; L555; B1 (i); every prime s ≥ 5). "Good s ⟺ some column n with ⌊(s + 1)/6⌋ + 1 ≤ n ≤ s#/6 − 1 has both legs prime".
- b32. N13 (L757; L556; B1 (ii)). Survivors of the {2,3}-machine "periodic mod N = s#/6 with exactly 3∏_{7 ≤ g ≤ s}(g − 2) classes; class 0 is column N, outside the range; every other class has exactly one representative, in the range"; mirror law with d mod 5 classification; shared-striker law. Tested full periods s = 7..23 (L581).
- b33. N14 (L758; L557, L672; B1 (iii), B4 (iii)). The centre pair "survives every gear ≤ s, lies in the range, is the unique survivor pair with 3d < s, and its four legs are pairwise coprime with every prime factor > s; the copy machine has no survivor pair with 15d < s at any s". Tested: uniqueness at "every prime s ≤ 2000, 301 primes" (L579).
- b34. N15 (L759; L558, L673; B1 (iv), B4 (iv)). "If ¬Good s then two distinct primes g, h ≥ s + 2 with g² ≤ s#/2 − 2, g | (s#/2 − 4)(s#/2 − 2), h² ≤ s#/2 + 4, h | (s#/2 + 2)(s#/2 + 4)".
- b35. N16 (L760; L559; B1 (v); every prime s ≥ 11). Block rigidity ("a prime ≥ 11 divides at most one; 7 divides two exactly when j ≡ 2 (mod 7)", L559); "exactly 2∏_{11 ≤ g ≤ s}(g − 6) survivor-block classes mod M"; "under ¬Good s every survivor block is struck by at least three distinct acting primes of (s, isqrt(s#)], one per column; a survivor block with at most two distinct acting strikers gives Good s". Tested: survivor blocks at s = 11..29 "10, 70, 770, 10010, 170170, 3913910"; "0 cases" of a prime ≥ 11 dividing two numbers at s = 23 (L581).
- b36. N17 (L761; L560; B1 (vi)). Three heads per gear; "no prime above g acts on them"; "a head is a twin ⟺ no prime of [7, g] divides a leg (g ≥ 7) ⟺ no prime of [7, g) divides a leg (g ≥ 11)". Tested "every prime g ∈ [7, 10000], 1226 gears, 3678 heads": "0 violations at 1226 gears; the reveal rule with [7, g) fails at g = 7 only" (L585).
- b37. N18 (L762; L597(a)-(c); B2 Lemmas A, B, C). Shelf Sh(s) has 4k columns; "gear s strikes exactly the left end and the midpoint, gear s + 2 exactly the midpoint"; "no prime above s acts on the shelf, a shelf column is a twin ⟺ no prime of [5, s] divides a leg, and the composite shelf legs clear of every prime below s are exactly s² and s(s + 2)". Tested 78 nodes 29 ≤ s ≤ 3000: 0 violations (L617-619).
- b38. N19 (L763; L597(d); B2 Lemma D). Near-gear map: "For a prime h = s − 2d with 4d² + 10d − 2 < s the shelf marks of h are exactly the column 6k² − 2d(d + 1)/3 (d ≡ 0 mod 3) or the two columns 6k² − 2d(d + 1)/3 and 6k² + 2k − 2(d + 1)²/3 (d ≡ 2 mod 3)". Tested: "0 (370 instances)" (L620); "128 near-gear instances under the sharp condition" (L631).
- b39. N20 (L764; L597(e),(f); B2 Lemmas E-H). "A prime h | k strikes the shelf symmetrically about 6k² with the legs swapped; the midpoint is a copy ⟺ s ≡ 29 (mod 30)"; "the twin-node hypothesis contributes exactly (b) and C6"; "H3_s ⟹ Good s and (∀ s, H3_s) ⟹ K ⟹ twins unbounded". Tested: "0 (99 instances)" (L621-622).
- b40. N21 (L765; L639 P1, P2; B3; every twin node t ≥ 41). "No prime ≤ a strikes any lift (kA − t − 2, kA − t), k ≥ 1; every prime p ∈ (a, t + 2] strikes exactly the k-classes t·A⁻¹ and (t + 2)·A⁻¹ mod p". Tested T4: "30 nodes, k ≤ 3t, 36,054 lifts": 0 mismatches (L657).
- b41. N22 (L766; L639 P3-P5). "The lift k = 1 is struck by neither t nor t + 2; the lift k = t#/a# is (t# − t − 2, t# − t) and never a twin"; "a range lift is a twin ⟺ no prime of (a, isqrt(kA − t)] divides a leg".
- b42. N23 (L767; L641). "H_t ⟹ Good t; (∀ twin node t ≥ 41, H_t) ⟹ K ⟹ twins unbounded; every lift has lower leg ≡ −(t + 2) (mod 30); H ⟹ S1, and H restricted to the class-29 twin nodes ⟹ S1 ⟹ K."
- b43. N24 (L768; L663 P9). "If ¬Good t and a# > 2t + 2, the lift k = 1 is a range lift surviving machine a whose acting blamer g lies in (a, t) ∪ (t + 2, isqrt(a# − t)] and has neither g − 2 nor g + 2 prime."
- b44. N25 (L769; L670; B4 (i); every prime s ≥ 7). Off-copy tracks: "∏_{7 ≤ g ≤ s}(g − 2) survivor classes mod M, one representative each in [0, M − 1], every representative a range column; T11 = T29 − 2·5⁻¹, T17 = T29 − 3·5⁻¹ (mod M)". Tested exhaustively s = 7..23 (counts at s = 29) (L684-694).
- b45. N26 (L770; L671; B4 (ii)). Cross-class mirror "k ↦ M − 1 − k"; "both members survive iff gcd(9d² − 1, N) = 1"; shared striker "g | (s# − 2)(s# + 2), g | d, one leg type". Tested "every odd d < N at s = 7, 11, 13, 17, 19": failures 0 (L694).
- b46. N27 (L771; L674; B4 (v) repaired). "The classes 6n ≡ c (mod N) surviving 5..s at every s are exactly c ∈ {0, ±2, ±3, ±5, ±7, ±17}"; "a prime dividing legs of two distinct universal columns is ≤ 180 (exact maximum 130); for s ≥ 181 under ¬Good s the ten blamers are pairwise distinct". Tested "primes s ∈ [7, 300], 59 primes": 0 failures (L713).
- b47. N28 (L772; L719 G1-G3). "T_s ⟹ Good s; Good s ⟺ S1_s ∨ T_s; T_s ⟺ some range survivor of track 11 or 17 has both legs prime."

Measured-only statements of 4.10 (existence statements checked on bounded ranges, each named a stop):

- b48. (L442, L450) (∗)_s: "g_rev(s) exists" "at every node" of the 2990 twin nodes s ∈ [29, 300000]; "both hold at every s ≤ 300000 by the scan". 0 exceptions.
- b49. (L535-536, L550) W2(s) "holds at all 231" test nodes; "W2 holds at all 338 twin nodes s < 20000". 0 exceptions.
- b50. (L615-616, L603) H3 "0 failures at 78 nodes" (every twin node 29 ≤ s ≤ 3000); window form "0 failures (window twins 30 at s = 29 up to 53,804 at s = 2999)".
- b51. (L643-655) H_t: exhaustive at t = 41, 59, 107, 149, 197 (twin lifts 1778, 129244, 92, 85, 100); "T3 (49 twin nodes 41 ≤ t ≤ 1697 ...): a witness at every node". 0 exceptions.
- b52. (L721) T and S1 "both hold at every twin node s ≤ 599 (test table) and S1 at every s ≤ 39,377,242,978 (Lemma 28)".
- b53. (L509) W(s) "holds at every prime q ≤ 3000, ledger 5.1, and at the 24 nodes ≤ 617 of T1".

Section 5 and appendix:

- b54. (L780, L785-790) "Theorem (conditional). If K, then there are infinitely many twin primes." Status: "The whole derivation is the single kernel term `twins_unbounded_of_rangeAll (rangeAll_of_all_good hK)` (Lemma 11)". "Step 1 is reversible (Lemma 10). Step 3 is not reversible by any kernel theorem" (L794).
- b55. (L796) "Lemma 28: RangeStatement q for every q with 7 ≤ q ≤ 39,377,242,978, and Good s for every twin node 29 ≤ s ≤ 39,377,242,978". Status: "What is proved without K."
- b56. (L804-820) Kernel modules by lemma (table); "RangeDerived, RangeTopBand | not used in the chain" (L820).

### c. UNEXPLAINED REGULARITIES

Each item holds with zero or few exceptions in the stated range and the document gives no mechanism for it (where the document says so, its words are quoted).

- c1. (L314) Twin-gear missed copies: "(i) and (ii) fail together at 25 of the 26 twin nodes 29 ≤ p < 700 ...; only p = 239 has one revealed."
- c2. (L306) Copy M is a twin copy "true at p = 11, false at p = 7, 13, 17, 19, 23, 29, 31, 37, 41, 43".
- c3. (L328, L509) W(s) "holds at every twin node s ≤ 3000 (ledger 5.1), data not proof"; "no twin node with S1_s and ¬W(s) is known".
- c4. (L355, L368) "No counterexample to K, S1, S2, S3, W or NS is known at any size."; "No counterexample to (∗)⁺, W2, H3, H_t or T is known at any size."
- c5. (L394) Single-gear coincidences of the Størmer pairs: exactly six triples (q, e, g) for q ≤ 1500 ("exactly those five for q ≤ 61"; "one more at q > 61: (151, 17, 241)"; "none for q ∈ (151, 1500]"). The bound g ≤ 15e + 14 is proved (b22); the list itself is observed.
- c6. (L398, L405) Twin members of the 26-copy family: "none" at q = 37, 41, 47, 53, 59, 71, 101, 107; "0 at each" of s = 59, 71, 101, 107.
- c7. (L436) "least machine-clear member g*(s) = least revealed member g_rev(s) = 79" at s = 29, 41, 59, 71 and "127" at s = 101, 107.
- c8. (L440) "over the scan 912 of 2990 nodes have none [machine-clear member of D_s] ...; 2078 nodes have at least one".
- c9. (L441, L444) H* fails at "32 failing nodes in 4 clusters sharing g* = 1231 (11 nodes), 2621 (4), 21673 (15), 34231 (2); none in (33827, 300000]"; "Each of the four H* failures is a single fellow kill at slack 0 of the leg's floor, an algebraic split g² + a = (g − d)(g + d + K): 1231 = 35² + 6 and 34231 = 185² + 6 ...; 21673 = 3·85² − 2 ...; observation, not a theorem."
- c10. (L442) "(∗)_s | all | g_rev(s) exists | at every node; largest g_rev(s) − s = 6080 at s = 73607".
- c11. (L444) "Band width follows K_c." (largest offsets by class listed at L439).
- c12. (L467-480) Top band: every window survivor's mirror survives (proved), but mirror twins are 3, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1 at s = 29..197 and "0, 0, 2, 0, 0, 2, 1, 0, 1, 0, 2, 1, 1 (prp)" at the 13 further nodes.
- c13. (L491) "2174 of the 2175 pairs shared by 29 and 582 of the 583 shared by 109 are doubly deleted" (q = 19).
- c14. (L497-499, L505) H_mir witnesses "178, 12096, 3189" at s = 29, 41, 59; "H_mir is not refuted".
- c15. (L501) H_zone: "no zone member with c_g a twin copy at s = 29 ..., 41 ..., 59 ..., 101, 107, 137, 149, 179, 191, 197; the one zone twin below 200 is g = 79 at s = 71".
- c16. (L503) At s = 197 "the gears 167, 193, 197 strike no window copy not already struck."
- c17. (L536-537) "shelf(s + 2) holds a twin copy | holds | holds at all 231; fewest 2 at s = 41"; "shelf(s) twin-free | only s = 29, 41 | exactly {29, 41} below 12000".
- c18. (L544) "at 34 of 231 nodes a tooth of g survives machine s ...; at the other 197 nodes every survivor on the shelf is a twin copy"; "On shelf(s″), s + 2 strikes no copy at 68 nodes and s″ is silent on its own shelf at 51".
- c19. (L576, L711) "a centre column is a twin only at s = 5, 7, 11, 17 (lower) and 5, 7 (upper); at every prime 19 ≤ s ≤ 600 both centre columns are deleted"; "Twin nodes ≥ 29 with a centre column twin: none in [29, 599]."
- c20. (L577) "s + 2 is a centre striker only at s = 107 (109 | 107#/2 + 2); no striker divides s# ± 2".
- c21. (L583) "the first survivor block above s already has ≤ 2 strikers at every node" (57 twin nodes s ≤ 2000); "every twin node 59 ≤ s ≤ 1997: j = 601 (18041, 18043, 18047, 18049, 18059, 18061), six primes, 0 strikers, 3 revealed columns".
- c22. (L585) Heads: "gears with 0/1/2/3 twin heads: 1074/143/7/2 (three at g = 13, 97)"; "least g > s with c_g revealed: 79 (s = 29, 41, 59, 71), 127 (101, 107), 223 (137..197)". (The class split 40/71/52 is given a mechanism at L587: "Gear 7 never strikes the class-17 head in either case".)
- c23. (L623-625) "no class-29 shelf twin | exactly s = 29, 41"; "twin-free shelf among the 31 nodes s ≤ 1000 | none"; "minimum shelf twins ... 2 at s = 29 only".
- c24. (L655) "k = 1 is a twin at 0 of 49 nodes"; least k "from 2 (t = 149) and 4 (t = 41) to 45,401 (t = 1301) and 66,799 (t = 1697 ...)".
- c25. (L661) "No twin node with ¬H_t is known."
- c26. (L713) Universal columns: twin universal columns "0 at s = 37, 41, 43 and at every prime 53 ≤ s ≤ 197 (9 of 42 primes in [7, 197] have at least one)".
- c27. (L715) "from s = 19 on no centre column is a twin, and from s = 107 on all four legs are composite at every tested twin node except 431."
- c28. (L715) "Instance datum: the copy track carries fewer twins than either off-copy track at every s = 7..23 (298408 against 298775 and 298875 at s = 23; 19017 against 19254 and 19178 at s = 19)".
- c29. (L633, L450) "no s at which K and H3 differ is known (both hold at every twin node s ≤ 3000)"; "no twin node at which S1_s holds and (∗)⁺_s fails is known".

### d. OWNER'S WORDS

No sentence in lines 298-822 is quoted from, or attributed to, the human. The range refers to instructions without quoting them:

- d1. (L354) "Counting, density, sieve-bound and linear-programming arguments are excluded by the rules". Reference to a rule, no quotation. Applied in the range at L446 ("a pigeonhole of patterns against members, a count, excluded") and L599 ("any conclusion from their numbers would be a count").
- d2. (L326) "Step 3 (the first alternative of the brief, settled exactly)". Reference to a brief, no quotation; the author of the brief is not named in the range. Followed through: Step 3 proves that "the pair (s, s + 2) itself never witnesses RangeStatement q for q ≥ s" (L326).
- d3. (L410, L446, L459, L505, L544, L546, L560, L564, L589, L629, L670, L674, L717) "the seed": each hypothesis started from a seed whose wordings are corrected or refuted in the lane. The author of the seeds is not named in the range. What happened to each seed is listed under e.

### e. CLOSINGS

Classes: (i) refuting instance in the repo's own data; (ii) proved impossible inside the repo, cited; (iii) closed by a label (an outside name, or "this is the conjecture" / an equivalence with an unproved statement, no refuting instance); (iv) closed as "a count"; (v) dropped without a reason.

- e1. (L306, L316) Euclid copy M as a route. Class (ii): "the class 0 mod M (the Euclid copies kM, legs k·p# ± 1) has no member in the range [4.3 Step 3(b)]. So Step 2 places a survivor exactly one copy past the top of the range and nothing inside it."; "nothing transports its survival into the range: "both legs prime" has no period [Lemma 19(g)]".
- e2. (L314, L316) "c_p or c_{p+2} is a twin copy" as a route. Class (i): "p = 29: c_29 = (869, 871) = (11·79, 13·67), c_31 = (989, 991) = (23·43, prime); p = 41: c_41 = (1709, 1711) = (prime, 29·59), c_43 = (1859, 1861) = (11·13², prime)"; ""c_p or c_{p+2} is revealed" is false at p = 29, 41, 59, 71, 101, 107, 137, 149, 179, 191, 197".
- e3. (L314, L316) "shelf(p) holds a twin copy". Class (i): "Shelf(p) holds no twin copy at p = 29 and p = 41."
- e4. (L316) Twin-gears strategy closed at (U). Class (iii): "Equivalently: some j in [1, M − 1] surviving machine p is a twin copy; RangeCopyWindow p; the statement of 4.2." No refuting instance.
- e5. (L324) Hand-off structure. Class (iii): "the hand-off structure makes K at s = p_k exactly the statement "the chain extends by one twin under p_k#"; it does not weaken it."
- e6. (L332) Failure-shape and rung accounting. Class (iii): "Restatements of K's failure, not reductions."
- e7. (L334-336) Chain transfer closed at (★). Class (iii): "This is K itself."; W(s) "is also not justified for every s and is strictly stronger than (★)"; "the acting form of the copy statement is the fixed cut [Lemma 19(h)], a prime-pair-in-(√N, N] statement with N = s#, which no kernel theorem produces; the only existence theorems for primes the kernel uses (Lemma 2) each produce one prime, and (★) needs two primes at distance 2." No refuting instance; W(s) holds on all tested nodes (b12).
- e8. (L351) Every route that drops acting. Class (ii): Lemma 26(a) "with acting dropped, b(j) = lpf(30j − 1) is a total blame"; "deciding acting on a range survivor is deciding its twin-ness."
- e9. (L352-353) Outside theorems. Class (iii), outside names: "Mathlib has no theorem asserting a prime pair (p, p + 2) in any interval or above any bound."; "Brun gives an upper bound on π₂ only; Chen gives one prime leg and one leg with at most two prime factors and no interval; Zhang, Maynard and Polymath give pairs at distance ≤ 246 and no interval; Hardy–Littlewood's Conjecture B would give K (3.8) and is a conjecture."
- e10. (L354) Class (iv), with a cited cap: "Counting, density, sieve-bound and linear-programming arguments are excluded by the rules, and are proved capped on this object (ledger 2C; the wall's caps 6, 11, 11.77, 12)."
- e11. (L372) "Every hypothesis lane except B3 marked its own statement COLLAPSES: its exact content is either proved outright or reduces to an existence statement of the kind of the six stops". Class (iii).
- e12. (L410, L402) W_E0. Class (i): "false at s = 41 (all 26 copies have a composite leg, trial division to the square root, legs below 3·10¹⁴)"; e.g. "e = 2 lo: 141983456312701 = 197·720728204633".
- e13. (L410) The three seed mechanisms of A1. ""coincidence forced" runs the wrong way (coincidence is excluded for s ≥ 15e + 14, (S2))": class (ii). ""divisibility of s# ± 2 forced" is the rewriting (30lo − 1) + (30hi − 1) = s# − 2 [Lemma 21(a)] ending in the S5 band shape (L1 | gcd(d, s# − 2), ledger 2B.8)": class (iii), internal label. ""acting windows incompatible" is W(s) (4.8 Step 4), [locating]": class (iii), internal label.
- e14. (L414) A1 closed at S1_s. Class (iii): "the first unjustified step of any chain from Theorems A, B, C to K is S1_s itself (4.2)"; "no kernel, Mathlib or published theorem excludes 26 prescribed primes of (s, X] from dividing 26 prescribed integers near c_e s#/30".
- e15. (L446(1), L432-433) Band existence "for every twin node s some g ∈ D_s has J_g ∈ S_s". Class (i): "false at s = 29 and s = 41"; "D_29 = {29, 31, 37, 41, 43}, all machine-killed: 869 = 11·79, 871 = 13·67; 989 = 23·43; 1379 = 7·197; 1711 = 29·59; 1859 = 11·13²".
- e16. (L446(2)) Seed clause "no prime ≥ g strikes c_g". Class (i): "false at g = 29, since 79 | 869 = 30·29 − 1 (79² = 6241 > 871, so 79 does not act); repaired and proved: no prime ≥ g both strikes and acts on c_g".
- e17. (L441) H* "g*(s) is revealed". Class (i): "s = 809: g* = 1231, fellow killer 1163 (1231² + 28 = 1515389 = 1163·1303, 1515391 prime), g_rev = 1427".
- e18. (L446) "Candidates worked by the hypothesis lane and collapsed" (five): "g = s or s + 2 (4.6 Step 4e, 4.7)" (class (i) through e2); "the escape-class CRT construction (its least representative would have to be a prime in (Z, Z + √(22Z)), no theorem)" (class (iii), "no theorem"); "g = minFac(s# ± 1) or minFac((s# ± 2)/4) (unrelated to the kill classes)" (a four-word reason, no instance and no proof cited: class (v)); "mirror of a missed copy (g² + g′² = s# − 40, no theorem)" (class (iii), "no theorem"); "the same-pattern rule (a pigeonhole of patterns against members, a count, excluded)" (class (iv)).
- e19. (L450) A2 closed at (∗)⁺. Class (iii): "the prime-producing theorems of the kernel and Mathlib produce the gear g and never a prime value of g² + A_g; no published theorem places a prime g in a prescribed interval with g² + A_g and g² + B_g both prime (4.4)". No refuting instance: "g_rev(s) exists" at all 2990 nodes (b48).
- e20. (L505(a)) "The mirror of a window twin is a twin copy". Class (i): "s = 41, k = 8: copy 8 = (239, 241) is a twin copy in Win_41, and its mirror M − 8 has lower leg 41# − 241 = 304250263526969 = 43·7075587523883".
- e21. (L505(b), L501) H_zone. Class (i): "s = 29 (T4), also s = 41, 59"; "{29, 31, 37}: 869 = 11·79, 871 = 13·67; 989 = 23·43; 1379 = 7·197".
- e22. (L505(c)) H_mir. No refuting instance; class (iii): "H_mir is not refuted (178, 12096, 3189 witnesses at s = 29, 41, 59) but is, by (v.7), a family of S1_s witnesses whose upper-gear content is trial division of two numbers near s#; it does not use acting essentially and was not proposed."
- e23. (L509) A3 closed at (TB) = W(s). Class (iii), internal label: "TB is stronger than S1 and K in the proved ordering, is the W(s) statement already recorded in the chain-transfer row of 4.9 as a sufficient condition, and is a locating reduction of the range to the window." No refuting instance.
- e24. (L544, L546) Seed's second-shelf count "about 2d₂/15". Class (i): "15·(teeth of g on shelf(s″)) − 2d₂ ranges from −22 (s = 3119) to +26 (s = 8969), so the seed's "about 2d₂/15" is not an exact statement"; "is not asserted".
- e25. (L550) A4 closed at W2. Class (iii), internal label: "W2 is the statement of 4.5 (3e)(i) and 4.8 Step 7(A) with the cut moved from (s + 2)² to nextprime(s + 2)² and the teeth of s + 2 removed by hand; [locating]." No refuting instance; W2 holds at all 338 nodes (b49).
- e26. (L589(a), L572) "The centre pair holds a twin at every twin node". Class (i): "false at the first node s = 29"; "A = 3234846611 = 263·12299797; B = 3234846613 = 43·167·450473; C = 3234846617 prime; D = 3234846619 = 37·87428287".
- e27. (L589(b)) Seed reveal rule with [7, g). Class (i): "false at g = 7, third head (77, 79), 77 = 7·11, [7, 7) = ∅; repaired forms proved".
- e28. (L564(b)) "some survivor block in the range has at most two distinct acting strikers in (s, isqrt(s#)]" ⟹ K. No refuting instance (it held at all 57 tested nodes, c21); closed with: "its hypothesis is not proved for any general s and is stronger than K as far as proved." Class (iii).
- e29. (L593) B1 closed at C0. Class (iii): "C0 is the chain-transfer stop (★) of 4.8 in column coordinates (t = 6n − 1), not a new statement."
- e30. (L599, L631) Far gears on the twin-node shelf. Class (iv): "nothing forces a column to escape them, and any conclusion from their numbers would be a count."; "each prime h ≥ 4k meets the shelf in at most 2 columns and h < 4k in at most 2⌈4k/h⌉ (a description; no existence is drawn from it)".
- e31. (L629) "The hypothesis lane's own candidates collapsed to H3." The candidates are not named in the range and no reason is given: class (v).
- e32. (L633) B2 closed at H3. Class (iii), with an outside name: "no kernel, Mathlib or published theorem moves a twin pair into it; for bearing only: R. C. Baker, G. Harman, J. Pintz, "The difference between consecutive primes, II" ... give a prime in (x, x + x^0.525] for large x ... with nothing about pairs". No refuting instance; H3 holds at all 78 nodes (b50).
- e33. (L661, L665) B3 closed at H_t. "**Refuted.** Nothing. No twin node with ¬H_t is known." Class (iii): "no theorem moves a twin pair into a prescribed class modulo a# inside (t, t#]".
- e34. (L717(1), L704) W_c. Class (i): "W_c at s = 29: L1 = 3234846611 = 263·12299797, L2 = 3234846613 = 43·167·450473, L4 = 3234846619 = 37·87428287, L3 = 3234846617 prime".
- e35. (L717(2)) "exactly the ten classes of C10 survive 5..s at every s". Class (i)/(ii): "the class c = 0 (column N, legs s# ∓ 1) survives at every s and is not in C10"; "repaired form proved (eleven classes; ten with range representatives)".
- e36. (L717(3)) "Some universal column is a twin at every twin node s ≥ 29". Class (i): "s = 41 ...: every one of the ten has a composite leg with an exact divisor: c = 2: 71 | lower leg; −2: 617; 3: 241; −3: 3137; 5: 315937; −5: 55697 (upper leg); 7: 359; −7: 283; 17: 71 (upper leg); −17: 3727".
- e37. (L717(4)) The three-lift law. Closed by a count compared with an outside enumeration (the refuting number is not from the repo's data): "it would give at least ∏_{7 ≤ g ≤ 29}(g − 2) = 71,569,575 twin pairs in (29, 29#], while the exhaustive enumeration of T. R. Nicely (Virginia J. Sci. 46 (1995), 195–204) gives π₂(10¹⁰) = 27,412,679 and 29# = 6,469,693,230 < 10¹⁰; refuted by an exact count against an exhaustive enumeration, as the lane reported it." The document's own table has at s = 29 "not computed" for the twin counts (L692). Nearest class: (i), with the instance taken from outside.
- e38. (L676, L721) B4 closed at T. Class (iii): "the primality of s#/2 ± 2, ± 4 is a question of the kind of the primorial primes s# ± 1"; "T is the 4.2 stop transposed to the off-copy tracks and carries the same content". No refuting instance for T.
- e39. (L736, L798) Round and document closing. "No hypothesis PASSED; none was RESTORED (nothing was refuted by a test lane, so no defence ran)."; "The keystone is not proved, and the final theorem stands in its conditional form."

### f. LOOSE ENDS

- f1. (L342-343, L361-366) Converses marked open and not taken up in the range: "S1_s ⟹ Good s (Lemma 15); converse open"; "(∗) ... converse open"; "(∗)_s ⟹ (∗)⁺_s ⟹ S1_s ⟹ Good s; converses open"; "W(s) ⟹ S1_s ⟹ Good s; converses open"; "W(s) ⟹ W2(s) ⟹ S1_s ⟹ Good s; converses open"; "K ⟹ H3 open"; "H ⟹ S1 ⟹ K ...; converses open".
- f2. (L332) "K ⟹ NS is unproved."
- f3. (L446, L774) Ledger not yet updated with the round's refutations: "a candidate new row for ledger section 4"; "Refuted general statements of the round (each a candidate for ledger section 4, with its counterexample)".
- f4. (L740, L796) N1-N28 not formalised: "none has been put to independent verifiers or to Lean"; "these by prover-lane arguments not yet in the kernel".
- f5. (L372, L822) Certificates not re-run and scripts outside the repo: "they are lane certificates and were not re-run here"; the second-round scripts "live in the round's scratchpad (`scratchpad/k2/` ...), outside `C:/dev/primes`".
- f6. (L480) A3 test T1 cut short: "time guard stopped before 641".
- f7. (L472, L477, L479, L480, L399) Primality left at prp (not certified): mirror twins at s = 71, 179, 197 and the 13 further nodes; "e = 9 lo and e = 49 hi (prp)" at q = 61.
- f8. (L444) The algebraic-split shape of the four H* failures: "observation, not a theorem." Nothing later picks it up.
- f9. (L505(c)) H_mir: "is not refuted ... and was not proposed." Witnesses at all three tested nodes; no later treatment.
- f10. (L564(b), L583) The few-striker block strengthening: "its hypothesis is not proved for any general s"; it held at every one of the 57 tested nodes; no later treatment.
- f11. (L577) Centre-pair blamers: "g ≠ h wherever both known" (some blamers not found); "197: ... lpf > 10⁷ capped" (L708).
- f12. (L593) "C0 ⟹ S1 not proved".
- f13. (L633) "K ⟹ H3 not proved"; "H3_s ⟹ S1_s not proved"; "S1_s ⟹ H3_s not proved"; "H3 and W(s) are incomparable as proved".
- f14. (L663) "whether k = 1 is itself a range lift, i.e. A > 2t + 2, is not decided for every t, Good a giving only t + 2 ≤ A".
- f15. (L663) "(A first run of the check script exceeded the five-minute cap and was killed; no process remains.)" The checks reported are at "the 16 twin nodes 41 ≤ t ≤ 347, k ≤ 2t".
- f16. (L665) "K ⟹ H not proved"; "S1 ⟹ H not proved".
- f17. (L691-692) B4 Part A: at s = 23 total twins "896058 (no direct count)"; at s = 29 twins "not computed".
- f18. (L715) "Instance datum: the copy track carries fewer twins than either off-copy track at every s = 7..23". No mechanism, no follow-up.
- f19. (L721) "K ⟹ T not proved"; "W_c(s) ⟹ S1_s is not proved".
- f20. (L450) "no converse is proved (a revealed range copy is a missed copy only when 30j − 1 − A is the square of a prime; copy 1 = (29, 31) is not)".
- f21. (L509, L550) "the converses are not proved (no theorem moves a revealed range copy below (s + 2)²)"; "the converses are not proved (no kernel or Mathlib theorem moves a twin copy from below s# to below s″²)".
- f22. (L391) "(c_e, ε_e, k_e) a function of M mod 30 alone (tested, not in H)": observed with "8 classes, first at q = 13, 17, 19, 23, 29, 41, 59, 71"; the prover's corollary A2′ (L412) states dependence on "e and M⁻¹ mod 15 only".
- f23. (L798) "What is not proved. K, in every one of its equivalent forms E1 to E10; every statement S1 to S4 above it; each strategy's first unjustified step named in 4.3 to 4.8; and the six second-round stops of 4.10 that differ from them, namely (∗)⁺ (A2), W = (TB) (A3), W2 (A4), H3 (B2), H_t (B3) and T (B4), each proved to imply K and none proved to follow from it."

### g. CONSTRUCTION ARGUMENTS

Each item: the argument "the machine must / cannot do X because of how it is built", then the exact line where it stopped.

- g1. Euclid copy (L306). Argument: "A prime r ≤ p divides p#, so r ∤ p# ± 1"; "no gear g ≤ p strikes it: copy M survives machine p". Stopped at L306: "But copy M is not a range copy of machine p: its upper leg p# + 1 exceeds p#"; and L316: "nothing transports its survival into the range".
- g2. The two missed copies at a twin node (L308). Argument: "g itself divides neither leg; no prime above g acts on c_g", so c_g is a twin copy iff no prime 7 ≤ h < g divides a leg. Stopped at L308: "A valid implication for every p; its hypothesis is not established."
- g3. Striker law and own-shelf silence (L310). Argument: a prime dividing a leg of both c_p and c_{p+2} lies in a fixed set of three; a twin gear ≡ 17 is silent on its own shelf. Stopped at L310: "neither asserts the existence of a revealed copy anywhere"; L316: "The striker law restricts which primes kill both of c_p, c_{p+2}, not two different primes killing one each".
- g4. Coincidence law on mirror pairs (L312). Argument: leg sums force a prime striking both members to divide p# ∓ 2 and d. Stopped at L316: "The coincidence law (Step 5(c)) constrains only the case in which one prime deletes both members; when two distinct primes g₁ ≠ g₂ > p delete lo and hi, g₁ | 30lo + e₁ and g₂ | 30hi + e₂ are unrelated, because the leg sums yield a divisibility relation with p# ± 2 only for a common divisor".
- g5. Window law (L328). Argument: "a prime h > s has h ≥ s + 2 and h² ≥ (s + 2)² > 30j + 1, so no gear above s acts on a window copy", so every window survivor is a twin copy. Stopped at L334: "Neither is justified for every s."; L336: "it never shows that a survivor is a twin copy".
- g6. The two new gears at a twin node (L330). Argument: s + 2 strikes a window survivor only by acting or at home, and neither is possible in the window. Stopped at L330: "This produces no twin; it shows the new gears create no new obstruction below (s + 2)²."
- g7. Rung accounting (L332). Argument: "the number of rungs falls by at most one per good step and rises by the number of twins in (a# − 2, a⁺# − 2]; the reach can stop only at a node with exactly one rung". Stopped at L332: "Restatements of K's failure, not reductions."
- g8. The barrier (L351). Argument: "with acting dropped, b(j) = lpf(30j − 1) is a total blame on the same gears and classes, so each stop must use acting". Stopped at L351: "deciding acting on a range survivor is deciding its twin-ness. Every standing statement that uses acting ... uses it through trial division on one copy up to its square root, which is finite at each s and not uniform in s."
- g9. Størmer pairs, A1 (L381). Argument: "Every gear p of [7, q] divides M, so every leg aM + b of the family ... is ≡ b (mod p), and p strikes it iff p | b, iff p | e² − 1, which no gear does for e ∈ E0"; "above q = 15e + 14 the two members are blamed on two distinct primes". Stopped at L414: "Theorems A to C leave S1_s where it was: they hold at s = 29 and 41 (where S1_s is true) and under ¬S1_s alike".
- g10. Missed-family band, A2 (L424). Argument: "the killers of c_g are exactly the primes h ∈ [7, g), and every one acts"; "on D_s every fellow row is excluded ... so reveal status on D_s is decided by the rows 7..s alone". Stopped at L450: "the machine clause is a class condition mod s# whose classes are singletons on F_s (4.4 Step 7(ii)), so on F_s it is trial division of one copy by the rows below g; the band form is false at s = 29, 41".
- g11. Mirror transport, A3 (L461). Argument: "the reflection k ↦ M − k sends the class a_p to −a_p and back, so the striking pattern of machine s on [1, M − 1] is symmetric about M/2 gear by gear"; "below that cutoff survival alone decides twin-ness, the one place in H where size alone decides acting". Stopped at L461: "survival transports, acting information does not."; L505: "Twin-ness has no period [Lemma 19(g)] and the reflection does not preserve it."
- g12. Shelf of s + 2, A4 (L519). Argument: "The primes ≥ s″ are removed by the acting cutoff: p² ≥ s″² > 30j + 1 on the shelf. So the acting set of every copy of shelf(g) is exactly [7, g]". Stopped at L519: "Acting is used at exactly one point, (a); every other clause is a congruence statement about the classes ±a_p, which is why the mechanism yields covering laws and never a surviving copy."; L550: "(a) is a cutoff, (b) a finite explicit set, (c) an identity, (d) equivalences, none an existence statement."
- g13. Centre pair and blocks, B1 (L562). Argument: "the copy centre is struck by 7 and the {2,3} centre survives: the prime 2 alone does the work (s#/2 ∓ 2, ∓ 4 are odd with 2-smooth offsets) and no gear of the machine reaches it"; "every survivor block needs three, one per column, since every gear ≥ 11 strikes the six numbers at most once". Stopped at L589: "the conclusion of (iv) (two distinct acting deleters, 43 and 37) is satisfied at a good node and contradicts nothing."; L562: "With acting dropped every block of six primes has six "strikers" (Lemma 26(a))."
- g14. Twin-node shelf, B2 (L599). Argument: "every composite shelf leg is struck by an acting gear of [5, s], no gear above s acts on the shelf"; "the two consecutive gears strike exactly the left end and the midpoint, and s + 2 removes nothing new"; "the near kills land on two parabolas only". Stopped at L599: "Far gears h with 4d² + 10d − 2 ≥ s mark the two classes n ≡ ±6⁻¹ (mod h) at positions set by s mod h; nothing forces a column to escape them, and any conclusion from their numbers would be a count."
- g15. Lifts of the mirror class, B3 (L639). Argument: "Every prime p ≤ a divides A, so the legs of every lift are ≡ −(t + 2), −t (mod p), nonzero because p ≠ t, t + 2: the mirror class survives machine a at every lift"; "Each added prime p ∈ (a, t] strikes exactly two k-classes mod p". Stopped at L639: "only the size bound separates a twin from a blamed lift. Nothing forces a k to escape both the two classes of each added prime and the acting upper primes."
- g16. Tracks and centre pair, B4 (L676). Argument: "The three tracks see the gears 7..s identically (each gear forbids two residues of k mod g on every track), so the three survivor sets mod M are translates; the one asymmetry is class 0 on the copy track"; "single-gear double deletion is impossible (g | d = 1)". Stopped at L676: "Where it stops: nothing forces a leg of the centre pair, of a universal column, or of a track survivor to have no prime factor below its square root".
- g17. Kernel inventory as a construction statement (L350). "No kernel theorem produces, at a general size, a copy clear of a size-dependent set of gears, and no kernel theorem asserts a twin pair above an unexamined bound. The two theorems the kernel uses to produce primes (Lemma 2) each produce one prime."

---

## Document 2: research/proof/range_two_paths_2026-09-23.md, lines 1-903 (whole file)

Title (L1): "Record: Path A and Path B, seven angles (assembled 2026-09-23)". Sections: notation and script locations (L1-23), 1 Path A statements that stand (A1 escape, A2 inert, A3 stretch, A4 neighbours; L26-466), 2 Path B statements that stand (B1 translation, B2 rungs, B3 stabiliser; L470-702), 3 refuted statements with instances (L706-802), 4 not established (L806-835), 5 computations that did not finish (L839-852), 6 locating and counting residue in what stands (L856-903).

Status marks of the document (L3-7): "**[R]** I reproduced it with my own foreground scripts."; "**[C]** Carried from the adjudicator's check. I did not re-run it."; "The proofs are the adjudicated ones. I re-ran computations, not proofs." Every law below carries the mark the document gives it.

### a. OBJECTS

- a1. Case 1 and Case 19 (L10-11): "Case 1: g ≡ ±1, ±11 mod 30, with (A, B) = (28, 30) and r_1 = 29."; "Case 19: g ≡ ±7, ±13 mod 30, with (A, B) = (10, 12) and r_19 = 11."
- a2. The missed copy c_g (L12): "c_g = copy J_g = ceil((g² + 1)/30), with legs g² + A and g² + B."
- a3. t_h, chi, g′, d (L13): "t_h = 15⁻¹ mod h; chi(x) = [x² ≡ 19 mod 30]; g' is the next gear and d = g' − g."
- a4. Escape sets E_h^(c) and their sizes e_h (L32-34, L40-41): "A gear h < g strikes c_g iff g mod h lies in E_h^(c)"; "E_h^(1) = the unit roots of x² ≡ −28 or −30 (mod h)"; "E_h^(19) = the unit roots of x² ≡ −10 or −12 (mod h)".
- a5. Free count (L73): "The free count h − 1 − e1 − e19".
- a6. Image of J_g mod h (L78): "The image is {j : 30j − r_c is a nonzero square mod h}. It has (h−1)/2 elements, and each fibre is {±g}."
- a7. Escape classes (L95): "At level X there are 4·∏_{7≤h≤X}(h − 1 − e_h) escape classes per case, mod 30·∏h."
- a8. Gear-level join coordinates (L104): "Write g = kh + ρ with |ρ| < h/2. If h strikes leg L, then ρ² + L = mh with m ≥ 1."
- a9. Dormancy band (L119): "the open band (h, h + √(2h − B'))".
- a10. F_q, T_q, L_q (L146-148): "F_q = {g ≥ 7 : g² + A_g > q, g² + B_g ≤ q#}"; "T_q = {g ∈ F_q : g² + A_g > isqrt(q#)}"; "L_q = F_q \ T_q".
- a11. The blame b(g) (L149): "The blame is b(g) = lpf(g² + A_g), which is never g and never below 7."
- a12. The R14′ target and the revealed hand-off sequence (L174, L180): "for every prime q ≥ 7, the rows h < g leave some g ∈ F_q with both legs of c_g prime"; "the revealed gears 7 = g_0 < g_1 < … form an infinite sequence with g_{i+1}² + B ≤ (g_i² + A)# for every i".
- a13. Reach states of a gear at c_g (L191-196, L198-208): inert, A-only, B-only, both; "Each state is exactly a quarter of the unit classes."
- a14. Factor pools (L219): "prime factors of g² + 28 are ≡ 1, 2, 4 mod 7; of g² + 30 lie in S120 mod 120; of g² + 10 lie in S40 mod 40; of g² + 12 are ≡ 1 mod 3."
- a15. The n-th copy and K_n, Inert_c(n) (L231-234): "Copy J_g + n − 1 has legs g² + 2K_n and g² + 2K_n + 2, with K_n = 15n − 1 (case 1) or 15n − 10 (case 19)."
- a16. ell, the length of the inert run (L249-250).
- a17. Recurrence families of the inert set (L258-266): case 1 "n = s², with 15s² − 14r² = 1"; case 19 "n = (s² + 2)/3, with 5s² − 6y² = −1"; hosts (L275).
- a18. Density ranks r_L and free copies (L279-285): "r_L is the F2-rank of the square classes of −2K_n and −(2K_n+2) for n ≤ L".
- a19. p1, the silent run, and Prot (L302-303, L308, L318).
- a20. Protected length L, head copy, first cofactor h1, stretch l (L315-317, L334): "L = j_{g'} − J_g"; "In case 1 it is shelf(g) minus the head copy j_g, whose upper leg is g²."; "h1 = g + 2s"; "Stretch l = min(p1, L)".
- a21. Parabola λ_h(g), meets, inert heights (L352-354).
- a22. First-lap gap set E(h) (L382, L400): "Here E(h) is the set of first-lap gaps. It is a different object from the escape classes E_h of A1."; "The gears in (h, 2h) killed by h are exactly h + E(h)."
- a23. K(d) (L387-388, table L390-392): "h kills c_{h+d} iff h | d² + A'"; "K(d) lies in [7, (d² + 30)/2]".
- a24. The cofactor kappa and the six floor families (L405, L414): "kappa = (d² + A')/h = h + m − 2g"; "Kappa floors: 2 (F10, F30), 4 (F12e, F28e), 16 (F12o), 32 (F28o)."
- a25. r-th lower neighbour kill lists (L431).
- a26. Path B acting modulus and class copies (L475-478): "M(j) = ∏{g ≥ 7 : g² ≤ 30j + 1}"; "c(j, e) = j + e·5⁻¹ mod M(j)"; "r(j, e) = j + (e + tM)/5 with t = −e·M⁻¹ mod 5".
- a27. Exposure and source legs (L500): "exposure (j, e), j ≥ 4, n = 5j + e, both legs L1 = 6n − 1 and L2 = 6n + 1 prime".
- a28. Lap-level and column-exact acting sets (L481-483, L513).
- a29. Partners of a column (L514).
- a30. Class copies in the range, D, c0 (L517-518): "N = q#/30, jmin = ⌊(q+1)/30⌋ + 1"; "the class holds exactly N/M(j) − D copies in the range".
- a31. Exact downward transfer and upward pairs (L533-534).
- a32. Open offsets O_y and the affine stabiliser (L551-553): "|O_y| = ∏(p − 2)"; "The affine stabiliser is exactly {n → un : u ≡ ±1 mod every p in [5, y]}, with no translation."
- a33. The twist and the exposure map (L561, L565): "The twist is conjugation by Q = y'#/y#"; "The map is c' ≡ ε·c mod M with ε² ≡ 1."
- a34. Transfer cost, k*, e_down (L569-570): "The minimum over nonzero open offsets is 6k*·M, where k* = min{k : 6kM mod y# ∈ O_y \ {0}}."
- a35. X_fit^floor, X_top, C_min (L575-576, L608): "X_fit^floor(q, y) is the largest X with 6k*·X#/y# < q# − q."
- a36. Acting sets within a lap and the largest open-offset gap G_y (L619-626).
- a37. Fits (L631-632): "Translation fits: exactly 42→30, 48→90, 72→30, 102→60, all at y = 5."; "Signed fits".
- a38. Orbits, ties, forced pairs, fixed copies (L655, L659-660, L664, L676, L681): "Orbit = fibre {j' : j'² ≡ j²}"; "Tied gears (g | j'² − j²)"; "A pair is forced iff every gear in (q, sh(j')] divides t."
- a39. The Path B statements S1 to S4 as named in Section 3 (L748, L755, L759, L762): "S1 (the least translate is revealed)"; "S2 (the class has a revealed copy in the range)"; "S3 (the full orbit has a revealed copy)"; "S4 (every exposure has an exact transfer into the range)".

### b. EXACT LAWS

Path A, A1 escape:

- b1. A1.1 strike criterion (L30-37): "30·J_g = g² + r_c"; "The four targets are distinct mod every h ≥ 7"; "No h divides both legs of one copy. E_7^(1) = {}." Status "[R] Gears 7..30000; 10029 strike pairs with h < g ≤ 30000; 0 mismatches; 0 both-leg strikes."
- b2. A1.2 sizes and residue rules (L39-48): "e_h^(1) = 2 + (h/7) + chi₋₃₀(h) for h ≥ 11, and e_7^(1) = 0."; "e_h^(19) = 2 + chi₋₁₀(h) + (h/3)." Status "[R] Formulas checked against brute force for h ≤ 30000. The rules match Euler's criterion on all 78494 primes in [11, 10⁶], with 0 mismatches."
- b3. A1.3 independence of the four characters (L61-69): "chi₋₇, chi₋₃₀, chi₋₁₀, chi₋₃ are independent."; "Inert in both cases: {83,227,311,467,479,551,563,587,671,719,803,839} mod 840." Status [R].
- b4. A1.4 (L71-75): "E^(1) ∩ E^(19) = ∅."; "The free count h − 1 − e1 − e19 is at least h − 9. Equality holds first at h = 37, then 277, 373, 613, 757, 877."; "The free count is at least 2 at every gear". Status "[R] h ≤ 30000."
- b5. A1.5 image rule (L77-81): "e_h = 2·#({a_h, −a_h} ∩ image)." Status "[C] All h ≤ 400."
- b6. A1.6 dual rule (L83-92): "±x (with x < h/2) lies in E_h^(c) iff h is a prime factor of x² + A_c or x² + B_c and h > 2x." Status "[R] x ≤ 60, h < 5000."
- b7. A1.7 join at residue level (L94-101): "Passing row h refines each class (h − 1 − e_h)-to-1. No class is lost." Class counts "Case 1: 24, 144, 1440, 20160. Case 19: 8, 64, 512, 8192." Status [R].
- b8. A1.8 join at gear level (L103-116): "Row h is silent if ρ² < h − B (any k). For odd k it is also silent if ρ² < 2h − B'"; "Both inequalities are strict and both are attained: 652 pairs have ρ² = h − B, and 1623 odd-k pairs have ρ² = 2h − B'." Status "[R] All 10029 strike pairs."
- b9. A1.9 dormancy (L118-127): "Row h is silent on every g with |g − kh| < √(h − B), and with |g − kh| < √(2h − B') when k is odd."; "For h to strike c_{h'} (h' the next gear) needs (h' − h)² ≥ 2h − B'." Measured: "Consecutive gears up to 10⁷ (664575 pairs, maximum gap 154) give exactly two strikes: 13 strikes c_17 ... 17 strikes c_19 ... 0 violations of the next-gear bound." Status "[R] Consecutive pairs and row counts. [C] Block/parity rule for h ≤ 300, k < 40."
- b10. A1.10 escape classes nonempty (L129-132): "Each is a unit class, so by Dirichlet it holds infinitely many gears. Every row of H acts on each such gear g > max H, and none of them strikes it." Status "[C] Nonempty up to level 17."
- b11. A1.11 R11 (L134-142): (a) residue level versus gear level; "(b) Every unit class c mod M holds infinitely many gears whose c_g is struck by an acting row h < g."; (c′) "every case gear of the class above some point escapes every row h ≤ X iff every non-inert row h ≤ X divides M and c mod h ∉ E_h." Status "[R] Level-13 figures. [C] ... The (c′) mechanism check covered 3904 (class, row ∈ {17,19,23}) pairs, all resolved below 6·10⁷".
- b12. A1.12 R12′ (L144-164): "(i) With all primes ≥ 7 as rows and no cutoff, every c_g is covered."; "(ii) Acting on c_g ⟺ h ≤ g ⟺ h < g."; "(iii) Rows 7..isqrt(q#) with no cutoff leave uncovered exactly {g ∈ T_q : both legs prime}."; "(iv) On T_q the cutoff h < g and the ceiling isqrt(q#) are interchangeable; on L_q a non-cover rests on the cutoff." Figures q = 7..31 (table L155-160). Status "[R] Raw divisibility of both legs by every prime 7..isqrt(q#), up to 447839 at q = 31."
- b13. A1.13 range membership (L166-171): "c_g lies in machine q's range iff q − A_g < g² ≤ q# − B_g."; "For a family gear g ≤ q, every row acting on c_g is a machine gear." Status "[R] q ≤ 31. [C] q ≤ 3000."
- b14. A1.14 R14′ (L173-185): (ii) "The target holds for all q iff the revealed gears 7 = g_0 < g_1 < … form an infinite sequence with g_{i+1}² + B ≤ (g_i² + A)# for every i."; "(iii) The target implies the range statement and infinitely many revealed c_g." Measured (i): "It holds at every prime q ∈ [7, 39377242978] through the 328 revealed gears below 200000 (233 in case 1, 95 in case 19)."; "All 327 hand-offs below 200000 hold". Status [R].

Path A, A2 inert:

- b15. A2.1 reach (L189-216): case 1 "h reaches leg A iff h ≡ 1, 2, 4 mod 7; h = 7 never does."; case 19 "Leg A iff h mod 40 ∈ S40; leg B iff h ≡ 1 mod 3." Status "[R] ... Raw states for all primes 11..60000 match the class rule."; "[C] No actual strike falls on an unreachable leg for g < 200000."
- b16. A2.2 repaired general clause (L218-221): "on the n-th copy, a prime factor p of a leg g² + m has (−m/p) = 1 iff p ≠ g. p = g occurs exactly on the legs g strikes, so the clause holds throughout the silent run n ≤ p1(g)." Status "[R] 330 failures for g < 1000 and n ≤ g+1; all have p = g and none has n ≤ p1(g). [C] Factor pools for g < 10000."
- b17. A2.3 joint structure (L223-228): "(−30/h) = (−1/h)(−10/h)(−3/h)."; "7 is the only gear that divides one of 28, 30, 10, 12." Status [R].
- b18. A2.4 n-th copy (L230-238): "The state has period h in n."; "The case-19 state at n equals the case-1 state at n − 3·5⁻¹ mod h." Status "[R] Leg identities. [C] Stretch strikes for g < 6000; the shift; classes n ≤ 8."
- b19. A2.5 period counts (L240-247): "inert (h+1−a−b)/4; A-only (h+1+a+b)/4; B-only (h+1+a+b)/4; both (h−3−a−b)/4."; "All four states occur for every h ≥ 7." Status "[R] Primes 7..5000, both cases."
- b20. A2.6 (L249-256): "No gear is inert at every copy, and ell + 1 ≤ h." Measured over "the 17981 gears h ≤ 200000": "Maximum ell_1 = 8, at 14951 and 53231."; "Maximum ell_19 = 13, at 38639 only." Status [R].
- b21. A2.7 recurrence families and repaired gain rule (L258-276): "Inert(n) = Inert(1) ∪ {h | r : h A-only at n = 1} ∪ {h | s : h B-only at n = 1}." Status "[R] Recurrences. A direct search n ≤ 2·10⁶ finds only 3249 (case 1) and 177, 85009 (case 19). Hosts. [C] Observed changes."
- b22. A2.8 density law (L278-290): "Among non-divisor gears, those inert on copies 1..L have density 2^(−r_L)"; "Sign lemma: every class inside the span is forced negative."; "Possible ell values are {L : r_{L+1} > r_L}." Status "[R] Ranks, free copies, tallies. [C] Predictions." (L812: "It rests on Dirichlet. It was checked only for h ≤ 200000 and L ≤ 13".)
- b23. A2.9 least non-residue bounds (L292-299): "ell_1(h) < n(h), where n(h) is the least non-residue mod h."; "If ell_19 ≥ 4, then h ≡ 7 mod 8, 2, 3, 5, 7 are residues, and ell_19 < (2n(h) + 2)/3."; "n(h) < √h + 1." Status "[R] 0 violations; 284 gears have ell_19 ≥ 4."
- b24. A2.10 p1 formulas (L301-304): "Case 1: p1 = (kg − 14)/15 = t_g − 1, with k = 14, 4, 11, 1 for g ≡ 1, 11, 19, 29." Status "[R] g < 30000."
- b25. A2.11 whole-run inert pairs (L306-310): "The pairs (g, h) with h inert on the whole silent run of c_g are exactly (11,7), (29,7), (29,19) ... There are none in case 19."; "Proof bound: min(p1, Prot) ≥ (g−14)/15 in case 1 and ≥ (2g−13)/15 in case 19." Status "[R] g ≤ 200000, plus raw strikes on the three runs."

Path A, A3 stretch:

- b26. A3 formulas (L314-324): protected length "L = j_{g'} − J_g = (d(2g+d) − 30 + 18chi(g) + 12chi(g'))/30"; silent run p1 by class (table L320-322); "The term −2 + 12chi(g') + 2delta takes exactly the values {−2, 0, 10, 12}."
- b27. A3 gap conditions (L326-332): "d = s never occurs."; "L > p1 ⟺ d > s ⟺ g'² > g·h1 ⟺ g' > (g + h1)/2."; "L < p1 ⟺ d < s, with one exception: g = 13 (d = 4, s = 5), where L = p1 = 4."; "Case 19: g strikes nothing on shelf(g) iff d < s, i.e. iff (g, g+s−1] holds a prime."
- b28. A3 stretch (L334-337): "l ≤ 2 exactly at g = 7, 11, 17, 29"; "l ≥ 3 for every g ≥ 31; l = 3 first at g = 59." Status "[R] All 664576 gears 7..10⁷, plus a direct p1 scan for g ≤ 10⁴."
- b29. A3.1 n-th law on the protected region (L339-349): "The eligible gears on every copy of the region are exactly the primes in [7, g]."; "A copy of the region is revealed iff both legs are prime."; the four linear forms (L344-347). Status "[C] Gears ≤ 10⁴: 3,337,391 copies, 146,694 revealed."
- b30. A3.2 parabolas, meets, inert heights (L351-364): "h strikes the lower leg of J_g + n iff n ≡ λ_h(g), and the upper leg iff n ≡ λ_h(g) − t_h (mod h)."; "Inert heights per period: (h−1)/4, (h+1)/4, (h+3)/4, (h+1)/4 for h ≡ 1, 3, 5, 7 mod 8"; "E^19_n = E^1_{n − 3·5⁻¹}." Status "[R] Parabola rule for all h ≤ g ≤ 1500; inert heights for 7..2000; the tables. [C] Meets for h ≤ 600."
- b31. A3.3 leg rule and single-gear covers (L366-372): "h strikes two copies D apart iff h | D or h | 15D ± 1."; "No single gear covers a stretch with l ≥ 3."; "Covers occur exactly at: g = 17 by h = 7 ...; g = 29 by h = 11 and h = 13". Status "[R] Raw check, g ≤ 2·10⁵."

Path A, A4 neighbours:

- b32. A4.1 (R1) (L384): "No prime ≥ 7 divides two of d² + 10, d² + 12, d² + 28, d² + 30, for any integer d." Status "[C] d ≤ 200000."
- b33. A4.2 (R2) kill rule and K(d) (L386-395): table L390-392; "Kills: 295,748 with 7 ≤ h < g ≤ 10⁶; 6,788 with g ≤ 20000." Status "[R] K(d) both from raw kills and from the definition ... [C] The adjudicator's 3.08·10⁹-pair raw brute force."
- b34. A4.3 (R3) first-lap gaps (L397-402): "h kills c_g iff d ≡ e or 2h − e mod 2h. For d < h this means d = e exactly."; "|E(h)| ≤ 4". Status [C], 7 ≤ h ≤ 400000.
- b35. A4.4 (R4) kappa (L404-411): 2-adic, 3-adic, 5-adic classes of kappa. Status [C].
- b36. A4.5 (R5) distance law (L413-420): "Hence d² ≥ 2h − 30. On the g side, (d+1)² ≥ 2g − 29 in case 1 and ≥ 2g − 9 in case 19." Status "[R] F10 and F30 lists. [C] Other families; the copies-above law for g ≤ 4000."
- b37. A4.6 (R6) equality (L422-425): "g − h ≥ √(2h − 30), with equality iff kappa = 2 and A' = 30 (family F30)."; "F12e, F28e, F12o, F28o are sharp only for their own kappa floors." No mark.
- b38. A4.7 consecutive gears (L427-429): "Bertrand gives d < p, so e² + A' ≥ 2p and e ≥ √(2p − 30)."; "The previous gear kills c_next iff the prime gap lies in E(p). E(43) and E(47) are empty." No mark.
- b39. A4.8 (R7) complete lists for g ≤ 10⁸ (L431-453): the twelve lists; "r=6: none"; "The largest killed g is 4517."; "Conditional extension to 4·10¹⁸ holds for r ≤ 9: 9·1476 = 13284 < 14141.19. It fails at r = 10". Status "[R] All 5,761,452 gears to 10⁸."
- b40. A4.9 (R8) (L455-466): "Every range holds a c_g not killed by its r nearest lower gears (r ≤ 12, every q ≥ 7)"; for q ≥ 10¹⁵ a "repaired argument" using "Rosser–Schoenfeld". Status "[R] c_4519. r_max(10¹⁵) = 888,539; r_max(10¹⁶) = 2,637,438 in my float recomputation (the angle quotes 2,637,440). RS threshold 2.5527·10⁸. [C] The runs."

Path B, B1 translation:

- b41. B1 formulas (L474-479): "legs(r + kM) = legs(j, e) + 6(t + 5k)M."; "A gear g with g² > 30j + 1 strikes r iff 5j + e ≡ ±6⁻¹ − tM (mod g)."
- b42. B1.1 (L481-486): "For j ≥ 1 the two acting sets agree at offsets 0 and 2. At offset 3 they differ exactly at laps j = (g² − 19)/30 with g a prime gear ... and 30j + 17 prime." Status "[R]", laps 1..399999: "disagreements 0 / 0 / 59".
- b43. B1.2 translation at the source (L488-490): "For g ∈ A(j) and e ∈ {2, 3}: g strikes column 5j + e iff g strikes copy c(j, e)." Status "[C] Laps < 20000."
- b44. B1.3 inequalities (L492-498): "r < M(j); r − j ≥ (M + e)/5; 30r + 1 > 6M ≥ G'²."; "M(G) ≥ G'⁴ for G ≥ 19". Status "[R] The inequalities for j < 6000 and shelves ≤ 30000. [C] The rest."
- b45. B1.4 what an exposure constrains at r (L500-510): (i)-(v), e.g. "(ii) For g ∉ {L1, L2}: n is open at g, and the exposure removes at most one of the two strike classes, exactly when 3tM ≡ ±1 (mod g)."; "(v) Both source legs act at r for every exposure with j ≥ 12." Status "[R] (v), the instance and the measurement ... [C] (i)–(iv) for j < 3000."
- b46. B1.5 partners (L512-515): "M(n) > n² exactly for n = 28..31 and n ≥ 48."; "For n ≥ 48, every partner n' ≠ n has n'² ≥ n² + M(n)". Status "[R] n ≤ 399."
- b47. B1.6 class copies in the range (L517-530): "The count is ≥ 1 on every window lap. Above the window it is 0."; "D = 1 exactly at ..." Status "[R] Instances. Brute force over every range copy at q = 7, 11, 13 found 0 mismatches ... [C] q ≤ 101."
- b48. B1.7 exact downward transfer (L532-536): "From an exposed offset-2/3 column n to a copy j' with 5j' < n and (5j')² ≡ n² mod M(j'): j' is revealed, and M(j') ≤ n² − 25j'²."; "The upward pairs (n, 5j') are exactly (2,5), (3,5), (3,10), (3,25), (32,45)."; "For n ≤ 5·10⁶ there are 102,175 exposed columns and 157,062 pairs ... Every target is revealed." Status [R].
- b49. B1.8 range statement at small q (L538-541): "Revealed copies in the range at q = 7, 11, 13, 17, 19, 23: 4, 19, 152, 1517, 19017, 298408."; "q = 29..53 hold through copy 2 = (59, 61)." Status [R].
- b50. B1.9 "(13) Orbit measurement, not proved" (L543-546): "For q = 7..67, every window offset-2/3 exposure has a revealed stabiliser-orbit copy in the range." Status [C], measured, 0 exceptions.

Path B, B2 rungs:

- b51. B2.1 (L550-554): "|O_y| = ∏(p − 2): 3, 15, 135, 1485 at y = 5, 7, 11, 13."; "The affine stabiliser is exactly {n → un : u ≡ ±1 mod every p in [5, y]}, with no translation." Status "[R] y = 5, 7, 11: 2, 4, 8 maps."
- b52. B2.2 blocked laps (L556-558): "A gear g > y strikes (j, e) iff j ≡ (±1 − e)·Y⁻¹ mod g." Status [C].
- b53. B2.3 across rungs (L560-562): "Q·z' = z identically, i.e. a change of index under CRT." Status [C].
- b54. B2.4 exposure map (L564-566): "A(c') ⊂ A(c) is sufficient for exposure to transfer, and is exactly what the map alone guarantees." Status [C].
- b55. B2.5 transfer cost and floor law (L568-572): "every translate spans at least ⌊6k*M/y#⌋ laps, attained by the offset e_down = 6k*M mod y#."; "At y = 5 the only downward translates to positive centres are 72→30 and 102→60." Status "[R] All 54 pairs y ∈ {5, 7, 11, 13}, X ≤ 61. [C] The real-source scan."
- b56. B2.6 X_fit^floor table (L574-592). Status "[R] The floor column and the y = 13 counts. [C] The realised and exposed columns."
- b57. B2.7 mean and maximum cost (L594-606): "Every cost is at most X#/2 − 3M."; "At y = 5: mean = max = k*·X#/5." Measured ranges table L599-603. Status [R].
- b58. B2.8 (L608-616): log10(C_min/(q# − q)) at X_top: "1.77 | 0.63 | 60.65 | 1308.42 | 6409.91" for (q, y) = (7,5), (7,7), (13,13), (19,13), (23,13). Status [R].
- b59. B2.9 acting sets within a lap (L618-628): "acting(0) = acting(12) in every lap j ≥ 1. Offset 18 differs exactly when 30j + 19 = g²."; "A lap splits into exactly 1 + #{primes g > y : Yj + 1 < g² ≤ Yj + y#} acting sets."; "This is proved for j ≥ 1 at 5 ≤ y ≤ 29."; G_y table. Status "[R] ... 0 failures in the half-open convention".
- b60. B2.10 fits (L630-633): "Translation fits: exactly 42→30, 48→90, 72→30, 102→60, all at y = 5." Status "[R] Sources ≤ 3000 at y = 5..17. [C] Extension to 10⁶."
- b61. B2.11 wall (L635-638): "X'# > nextprime(X')² for X' ≥ 7. The single exception is c' = 30 at y = X' = 5." Status [C].
- b62. B2.12 (L640-642): y = 13, shelf 17: "The centres are 312 and 348. Their nearest known-opening translates are 150150 and 30030, both at or above 19² = 361." Status [C].

Path B, B3 stabiliser:

- b63. B3.1 (L646-648): "They are exactly c = 0, U² ≡ 1 mod q#/6, with U ≡ ±1 mod 5. No shift by r·(q#/30), r = 1..4, preserves S." Status "[R] q = 7..17: 4, 8, 16, 32 maps."
- b64. B3.2 survivor classes (L650-652): "Class 0 is a survivor but has no copy in the range. Each of the ∏(g−2) − 1 nonzero survivor classes has exactly one copy in the range." Status "[R] q = 7..19."
- b65. B3.3 orbits and B3.4 ties (L654-661): "uj ≡ j iff D_u | j."; "Tied gears (g | j'² − j²) have equal status on j and j'. Untied gears strike at most one of them." Status [C].
- b66. B3.5 fixed copies (L663-669): "u ≠ ±1 fixes exactly M/D_u − 1 copies."; "For u ≠ ±1: √(M+1) ≤ u ≤ M − √(M+1)." Status "[R] Fixed sets. [C] Bounds."
- b67. B3.6 window below √M (L671-673): "p⁴ < 30q# is sufficient. It agrees with the direct test at every prime q in [7, 20000]; both fail at q = 7." Status [R].
- b68. B3.7 (L675-678): "For a forced pair, REV(j) ⇒ REV(j')."; "Forced pairs at q = 7..23: 3, 16, 65, 166, 539, 1709, with 0 counterexamples." Status [R].
- b69. B3.8 (L680-687): "A pair is forced iff every gear in (q, sh(j')] divides t."; "A forced pair never goes upward." Status [R].
- b70. B3.9 repaired (9) (L689-696): (a)-(d); "Forced ties from columns: exactly 2→1, 3→1, 3→2, 8→3, 13→3, 13→4, 3→5, 32→9."; "Bounds: G(j') ≥ 25j'² for j' ≥ 10, and G(j') > j'² for j' ≥ 4." Status "[R] j' ≤ 3000."
- b71. B3.10 (L698-699): "Only q = 7, u = 6." Status [C].

### c. UNEXPLAINED REGULARITIES

- c1. (L122-125) "Consecutive gears up to 10⁷ (664575 pairs, maximum gap 154) give exactly two strikes: 13 strikes c_17 ... 17 strikes c_19". The necessary inequality is given; finiteness is listed open (L818).
- c2. (L140) Level-13: "In 1821 classes the first gear with c_g struck is the class's first gear; 121 classes have one revealed gear before it; 10 have two."
- c3. (L177-178, L860) R14′ target "holds at every prime q ∈ [7, 39377242978] through the 328 revealed gears below 200000"; "the least witness is always 7" (q = 7..29); "198437 alone serves every prime q in [31, 39377242978]".
- c4. (L182) "All 327 hand-offs below 200000 hold".
- c5. (L252-253, L811) "Maximum ell_1 = 8, at 14951 and 53231. Maximum ell_19 = 13, at 38639 only."; "the maxima 8 and 13 are measurements."
- c6. (L276) "A direct search n ≤ 2·10⁶ finds only 3249 (case 1) and 177, 85009 (case 19)."
- c7. (L288-289, L812) Density-law tallies predicted against observed; "is weaker for case 1 at L ≥ 5 (14, 7, 2 observed against 17.6, 8.8, 4.4 predicted)".
- c8. (L375-377, L816) Empty head stretches for g ≤ 10⁶: "(17,2,3,2,2), (29,2,1,3,1), (37,4,7,10,7), (41,2,10,5,5), (149,2,9,19,9)"; "Protected regions with no revealed copy: g = 17, 29, 41."; "Are there finitely many? Measured only to g = 10⁶ (5 stretches, 3 regions)."
- c9. (L401) First-lap kills per h over 7 ≤ h ≤ 400000: "{0:28574, 1:4961, 2:313, 3:9}".
- c10. (L417-419, L817) Floor kills up to 10⁶ by family "F10 11, F30 6, F12e 12, F28e 5, F12o 30, F28o 42"; "Is any of F10, F30, F12e, F28e, F12o, F28o infinite?"
- c11. (L431-446) r-th lower neighbour kill lists for g ≤ 10⁸ are finite and short for r ≤ 12 ("r=6: none"); "The largest killed g is 4517."
- c12. (L448-451) "Least nearest-killer rank (searched to r = 300): 39 in [10⁵, 10⁶) ...; 103 in [10⁶, 10⁷) ...; 275 in [10⁷, 10⁸)".
- c13. (L509, L826) "Measured, not proved: for all 187,237 exposures with 4 ≤ j < 2·10⁶ (25,343 with j < 200000), neither source leg strikes r."
- c14. (L535, L879) Downward-transfer targets: "Pairs per target copy: {1: 102173, 2: 40822, 5: 9021, 6: 1693, 8: 1657, 9: 1671, 14: 17, 19: 2, 20: 3, 27: 3}"; "the targets reach at most copy 27".
- c15. (L544, L823) "For q = 7..67, every window offset-2/3 exposure has a revealed stabiliser-orbit copy in the range."; "No proof; measured to q = 67."
- c16. (L599-605, L828) Mean cost near a quarter of X# (y = 13: "[0.2495, 0.2508]"); "Mean cost ≈ X#/4. Unproved."
- c17. (L829) "A closed bound on k*. None; the measured maximum is 9."
- c18. (L631, L782) Translation fits "exactly ... all at y = 5"; "a fit at y ≥ 7. There is none".
- c19. (L672, L834) "p⁴ < 30q# ... agrees with the direct test at every prime q in [7, 20000]"; "Necessity of p⁴ < 30q# in B3.6 is unproved."
- c20. (L682-685, L833) Above-window forced pairs at q = 7..23: "0, 1, 3, 3, 17, 18"; "no structural rule for when the gears in (q, sh(j')] divide t (measured only for q ≤ 23)".
- c21. (L699) "Invariant revealed sets. Only q = 7, u = 6."
- c22. (L754, L758) Failure counts of S1 and S2 by q (q = 13..47): "3, 5, 7, 11, 13, 18, 24, 27, 36, 44" and "3, 2, 2, 4, 2, 5, 6, 4, 9, 13"; no rule given for which sources fail.

### d. OWNER'S WORDS

The document is written in the first person by the assembling agent (L4, L7, L850). No sentence is attributed to the human by name. Statements quoted from "the brief" and from the angles:

- d1. (L708-709) "The brief's survivor-class line ("each survivor class has exactly one representative copy in the range")." Followed through: refuted for one class. "It fails for class 0, which has no copy in the range. [R] q = 7..19." The repaired form is B3.2 (L651).
- d2. (L716) "R12 under the brief's upper set." Followed through: "The ceiling system is not a total cover at any q = 7..31 (uncovered 3, 3, 6, 10, 19, 62, 168, 585)." The repaired form is R12′ (L144-164).
- d3. (L856-903) Section 6 applies the rule against locating and counting to the standing statements, tagging each angle's residue ("Locating and counting residue in what stands"). The rule itself is not quoted in this document.
- d4. (L713-796) The statement titles quoted in Section 3 (for example "Divisor gears are always inert", "Every head stretch holds a revealed copy", "Exposure never passes upward", "only u = 1 keeps height", "ties never carry exposure upward") are angle statements; the document does not say who first worded them. What happened to each is listed under e.

### e. CLOSINGS

Section 3, "Refuted statements, with instances" (L706-796). Every numbered item is class (i), a refuting instance in the repo's own data:

- e1. Item 0 (L708-709), survivor-class line: "It fails for class 0, which has no copy in the range."
- e2. Item 1 (L713-715), R11(c) as originally stated: "7 is the only gear ≡ 7 mod 35 (and mod 210) up to 10⁶. It is a case-19 gear, E_11^(19) = {1, 10}, and 11 divides neither 35 nor 210."
- e3. Item 2 (L716), R12 under the brief's upper set: "At q = 7 the uncovered gears are 7, 11, 13."
- e4. Item 3 (L717), dormancy with non-strict "within": "Both boundaries are attained: (31, 61) with ρ² = h − B, and (17, 19) with ρ² = 2h − B'."
- e5. Item 4 (L718-720), the general clause: "g = 11, n = 3 gives 209 = 11·19; g = 7, n = 2 gives 91 = 7·13; g = 7, n = 3 gives 119 = 7·17."
- e6. Item 5 (L721-723), "Divisor gears are always inert": "Case 1, n = 3, h = 11: 11 | K_3 = 44 closes leg A, but −90 ≡ 9 mod 11 is a square, so leg B is reachable and 11 is not inert."
- e7. Item 6 (L724-728), "A recurrence of the inert set gains exactly the divisor gears": "At n = 3249: 59 | r but 59 stays B-only; 19 | s but 19 was already inert."
- e8. Item 7 (L729-731), stretch (1) "exactly": "g = 13, copy 10: legs 299 = 13·23 and 301 = 7·43. Gear 17 strikes neither, and 19² > 301."
- e9. Item 8 (L732-734), stretch (iv): "It is off by (14/h) or (2/h). First failures: h = 17 for the 15n + 14 form, and h = 11 for the 5n + 2 form."
- e10. Item 9 (L735-737), "Every head stretch holds a revealed copy": "g = 37, copies 46..52: 1379 = 7·197, 1411 = 17·83, 1441 = 11·131, 1469 = 13·113, 1501 = 19·79, 1529 = 11·139, 1561 = 7·223. g = 17, 29, 41 and 149 also fail."
- e11. Item 10 (L738), the R6 header: "13→17 has d² = 16 while 2h − 30 = −4; 11→29 has kappa = 32."
- e12. Item 11 (L739), R5 wording: "It is attained at all six F30 kills."
- e13. Item 12 (L740-743), the R8(c) argument at q = 10¹⁵: "At that point the bound reaches only r ≤ 888,539 (913,612 with the full form)."
- e14. Item 13 (L744), K(d) without the mod-5 case filter: "It would wrongly add 7 to K(4), {11, 23} to K(6), and 113 to K(14)."
- e15. Item 14 (L748-754), S1: "(6,2) → 607: 18209 = 131·139."; "(10,2) → 13624: 408721 has spf 113."; "Failure counts at q = 13..47: 3, 5, 7, 11, 13, 18, 24, 27, 36, 44."
- e16. Item 15 (L755-758), S2: "q = 13, (6,2): the only class copy is 607, which is struck."; "q = 41, (47,3): M = 247357937827, and all 41 class copies are struck."
- e17. Item 16 (L759-761), S3: "Both counterexamples are sources above the window. q = 17, lap 14, offset 2: the only orbit copy is 7622 (spf 107 and 251). q = 29, lap 35, offset 2: 12 orbit copies, all struck".
- e18. Item 17 (L762-764), S4: "False for q ≥ 29. (2,2), n = 12: 144 − 100 = 44 ≡ 2 mod 7. 87 sources in laps 2..399 have no transfer."
- e19. Item 18 (L765), "Exposure never passes upward": "The upward pairs are (2,5), (3,5), (3,10), (3,25), (32,45)."
- e20. Item 19 (L766), (6) literal count at laps 0 and 1: "q = 7, lap 1 gives 7 against 6."
- e21. Item 20 (L767), (3) side clause at lap 1: "The least copy, 0, lies below the source."
- e22. Item 21 (L768-771), rungs (4) as a necessary condition: "42 → 60: A(42) = {}, A(60) = {7}."; "16 instances in total."
- e23. Item 22 (L772-776), rungs (5b) in floor coordinates: "Fails at 22 of 54 pairs"; "378 → −1939560 (64664 laps against 64664.1)".
- e24. Item 23 (L777), rungs (6a) as a statement about realised shelves: "At y = 13, shelves 29 and 31 give no translate shorter than the range for q = 19 or 23."
- e25. Item 24 (L778), rungs (6b): "The true minimum is 0.2286; 0.2458 is the (11, 37) value."
- e26. Item 25 (L779-781), rungs (7b): "Lap 0 at y = 5: 1 vs 2 (gears ≥ 5) and 2 vs 4 (all primes)."
- e27. Item 26 (L782), rungs (11): "There is none; the corrected instance is B2.12."
- e28. Item 27 (L783), rungs (12): "Lap 1: (47, 49) faces 7. This happens in 243 laps."
- e29. Item 28 (L784), stabiliser "only u = 1 keeps height": "q = 11: u = 34 keeps 14 and 35; u = 43 keeps 22 and 44."
- e30. Item 29 (L785-787), stabiliser (9) "ties never carry exposure upward": "3→2: 91 = 7·13. 3→5: 616 = 8·77. 32→9: 1001."
- e31. Item 30 (L788-791), stabiliser (11) header read pairwise: "q = 11: 41→8 (u = 34, t = −21), 27→6 (u = 43, t = −9), 43→34 (u = −1, t = −9). Each has tied set {7, 11}, gear 13 eligible but untied, and all four legs prime."
- e32. Item 31 (L792-796), stabiliser (12): "44 → 33: 989 = 23·43, with 23 untied."; "q = 23, u ∈ {163437, 2288131}: 4576236 → 28, target (839, 841 = 29²), 29 untied."

Closings outside Section 3:

- e33. (L701-702) B3.11 "(10), demoted": ""Every forced target lies in the window of its own shelf machine" is vacuous: it holds by definition." No refuting instance; closed by the word "vacuous". Nearest class (iii).
- e34. (L820) "Whether every c_g in a range can be killed by some gear. This is the same question as the primality of the legs across the range." Class (iii).
- e35. (L869-870) Path A stretch, closed by the label "locating": "It is locating-shaped data. Any claim that every region beyond some g holds a revealed copy would be locating."; "Stacking shelves to reach the range would split the range into bands; no standing statement does this." Class (iii), internal label; no refuting instance for regions beyond g = 41 (c8).
- e36. (L874-876) Path A neighbours, R8: class (iv) and label "locating": "Counting: the q ≥ 10¹⁵ part of R8 rests on a pigeonhole comparing gears in (x, 2x] with blocks of length √(2x − 30)."; "Locating: R8 places the witness missed copy at a bounded height ... That copy is not claimed revealed."; "External inputs: the maximal gap 1476 below 4·10¹⁸ and the Rosser–Schoenfeld constants."
- e37. (L859-861) Path A escape: "R14′(ii) phrases the target through successive witness positions ... Its bound is the range's own edge."; "The remaining counts are measurements over exact ranges and class structure". Class (iii)/(iv) labels on standing statements.
- e38. (L864-866) Path A inert: "The recurrence hosts ... locate recurrences of the inert set, not revealed copies."; "Counts of gear states: the period counts, and the 2^(−r_L) density law with its flagged tallies." Class (iv) label.
- e39. (L879-882) Path B translation: "For n ≤ 5·10⁶ the targets reach at most copy 27, and 102,173 of the 157,062 pairs land on copy 1, where the transfer is vacuous."; "(13) is the only positive range-level content, and it is a measurement over window sources."; "(3) and (5) bound the heights of translates and partners, which need not be revealed." Class (i) for the vacuity (data quoted), class (iii) label for the rest.
- e40. (L885-896) Path B rungs: items tagged "Located" ((5b)(ii), (6a), (6c), (8), (9), (10), (11)) and "Counted" ((6a), (6c), (6b), "(7b) for y ≥ 31, which rests on an inclusion–exclusion bound and is unresolved"). Class (iii) label "located" and class (iv).
- e41. (L899-903) Path B stabiliser: "The counts are measurements."; "(6), (10) and the always / sporadically / never taxonomy split machine q's range into the window and above the window."; "The height caps G(j') > j'², j' ≤ 9 and c0 > M/5 apply to forced-tie members, not to revealed copies." Class (iii) label "locating" and class (iv).
- e42. (L798-802) "Figure corrections (not refutations of statements)": four corrected figures (78495 → 78494; 1349 row-case pairs against 1049 rows; 12326371 against 4191739; float count 20 → exact 22).

### f. LOOSE ENDS

Section 4, "Not established (open questions)" (L806-835), each as written:

- f1. (L809) "R14 target. For every q, does some g in F_q have both legs of c_g prime? Equivalently, is the revealed hand-off sequence infinite? No argument yet shows the union of row exclusions leaves a family gear uncovered for every q."
- f2. (L810) "Converse. Does the range statement imply the R14′ target?"
- f3. (L811) "Is ell_c(h) bounded? Only the O(√h) least-non-residue bound is proved; the maxima 8 and 13 are measurements."
- f4. (L812) "Density law 2^(−r_L). It rests on Dirichlet. It was checked only for h ≤ 200000 and L ≤ 13 ... Ranks and free copies are computed only for L ≤ 60."
- f5. (L813) "Gears above g acting on copies beyond the protected stretch are not analysed; the threat set covers h < g only."
- f6. (L814) "The second reading of "h threatens every copy". It fails when l ≥ h. For l < h, where the inert heights fall relative to n = 0 is not classified."
- f7. (L815) "Later g-silent runs inside the protected region when L > p1: lengths not tabulated."
- f8. (L816) "Empty head stretches and regions. Are there finitely many? Measured only to g = 10⁶ (5 stretches, 3 regions)."
- f9. (L817) "Equality families. Is any of F10, F30, F12e, F28e, F12o, F28o infinite?"
- f10. (L818) "Finiteness of the previous-gear and r-th-gear kill lists unconditionally beyond 4·10¹⁸. The 10⁸ → 4·10¹⁸ extension rests on the published maximal-gap table, not re-verified."
- f11. (L819) "R8 for r > 12 when 149 ≤ q < 10¹⁵."
- f12. (L820) "Whether every c_g in a range can be killed by some gear."
- f13. (L823) "S3 for window sources. No proof; measured to q = 67. The refuter's q = 71..113 extension was not recomputed."
- f14. (L824) "S4-type existence for sources near n ≈ q#/6."
- f15. (L825) "Target-modulus transfer from sources above the range into the range."
- f16. (L826) ""No source leg strikes r" is a measurement only (j < 2·10⁶)."
- f17. (L827, L530) "The partner condition in B1.6 was never recomputed."; "The partner condition M(j) ≤ 25(N−1)² − (5j+e)² was carried and never recomputed."
- f18. (L828) "Mean cost ≈ X#/4. Unproved."
- f19. (L829) "A closed bound on k*. None; the measured maximum is 9."
- f20. (L830) "Upward landings (c' + 1 ≥ nextprime(X)²) were not studied."
- f21. (L831) "The destination-gear version (rungs R3) has no measurement."
- f22. (L832) "(7b) half (ii) for y ≥ 31. It needs either exact G_31 (3.3·10¹⁰ columns) or a non-counting proof of G_y ≤ 4√(y#)."
- f23. (L833) "Stabiliser: no structural rule for when the gears in (q, sh(j')] divide t (measured only for q ≤ 23)."
- f24. (L834) "Necessity of p⁴ < 30q# in B3.6 is unproved."
- f25. (L835) "The q = 23 tie check on non-machine gears covered only 2 units and gears ≤ 60."

Section 5 and in-text:

- f26. (L842) "Not attempted, beyond budget: exact G_31 by enumerating 3.3·10¹⁰ columns."
- f27. (L843-847) "Not recomputed: the refuter's q = 71..113 orbit extension (MR plus BPSW); the Path B partner condition; the published maximal-gap table; the Rosser–Schoenfeld constants."
- f28. (L848) "Path B translation worker's note: "machines q ≥ 53 not computed". This refers to the S1/S2 counts."
- f29. (L4, L15-22) The scripts are in a session scratchpad folder outside the repo ("C:/Users/Alex/AppData/Local/Temp/claude/.../scratchpad/rec2309/"); [C] items were not re-run (L5).
- f30. (L466) Figure discrepancy left standing: "r_max(10¹⁶) = 2,637,438 in my float recomputation (the angle quotes 2,637,440)."
- f31. (L216) "Six predicted triples are unrealised below 200000; they are realised beyond it (fill6.py)." Carried, not reproduced.
- f32. (L871) "(1) depends on reading "acts" as square-eligible."

### g. CONSTRUCTION ARGUMENTS

- g1. Escape classes survive every finite row set (L95-96, L130-131). Argument: "Passing row h refines each class (h − 1 − e_h)-to-1. No class is lost."; "Each is a unit class, so by Dirichlet it holds infinitely many gears. Every row of H acts on each such gear g > max H, and none of them strikes it." Stopped at L135-136: "At residue level, row exclusions are complete classes r mod h with r ∈ E_h. At gear level a row acts only on g > h."; "(b) Every unit class c mod M holds infinitely many gears whose c_g is struck by an acting row h < g."; and L809: "No argument yet shows the union of row exclusions leaves a family gear uncovered for every q."
- g2. Dormancy of a row just above itself (L119-121). Argument: "Row h is silent on every g with |g − kh| < √(h − B) ... In particular it is silent on the open band (h, h + √(2h − B'))."; "For h to strike c_{h'} (h' the next gear) needs (h' − h)² ≥ 2h − B'." Stopped at L818: "Finiteness of the previous-gear and r-th-gear kill lists unconditionally beyond 4·10¹⁸."
- g3. Cover with no cutoff against cover with the cutoff (L149-152). Argument: "With all primes ≥ 7 as rows and no cutoff, every c_g is covered. The blame is b(g) = lpf(g² + A_g)"; "Rows 7..isqrt(q#) with no cutoff leave uncovered exactly {g ∈ T_q : both legs prime}."; "on L_q a non-cover rests on the cutoff." Stopped at L174-177: the target is "Measured coverage" only; L809.
- g4. Inert gears (L250, L246). Argument: "No gear is inert at every copy, and ell + 1 ≤ h."; "All four states occur for every h ≥ 7." Stopped at L811: "Is ell_c(h) bounded? Only the O(√h) least-non-residue bound is proved".
- g5. Protected region (L341, L348). Argument: "The eligible gears on every copy of the region are exactly the primes in [7, g]."; "A copy of the region is revealed iff both legs are prime." Stopped at L813: "Gears above g acting on copies beyond the protected stretch are not analysed"; L870: "Stacking shelves to reach the range would split the range into bands; no standing statement does this."
- g6. Single-gear covers (L367-368). Argument: "h strikes two copies D apart iff h | D or h | 15D ± 1. So consecutive copies force h = 7, and copies two apart force h ∈ {29, 31}. No single gear covers a stretch with l ≥ 3." Stopped at L375-376 and L735-736: several gears together do cover a stretch ("g = 37, copies 46..52"); L816 "Are there finitely many?"
- g7. Silent gear on its own shelf (L331-332). Argument: "Case 1: g strikes nothing on shelf(g) except the head copy iff d < s."; "Case 19: g strikes nothing on shelf(g) iff d < s, i.e. iff (g, g+s−1] holds a prime." Stopped at L815: "Later g-silent runs inside the protected region when L > p1: lengths not tabulated."
- g8. Distance law for neighbour kills (L405, L414-415, L423, L428-429). Argument: "g² + A' = h(h + 2d) + (d² + A'), so kappa = (d² + A')/h"; kappa floors; "Hence d² ≥ 2h − 30."; "The previous gear kills c_next iff the prime gap lies in E(p)." Stopped at L452: "Conditional extension to 4·10¹⁸ holds for r ≤ 9 ... It fails at r = 10"; L818.
- g9. R8, a missed copy untouched by its r nearest lower gears (L455-463). Argument: blocks of length √(2x − 30) against the number of gears in (x, 2x]. Stopped at L875: "That copy is not claimed revealed."; L874: "rests on a pigeonhole"; L819: "R8 for r > 12 when 149 ≤ q < 10¹⁵."
- g10. Translation law (L489, L501-506). Argument: "g strikes column 5j + e iff g strikes copy c(j, e)"; at r "the exposure removes at most one of the two strike classes"; "L1 never strikes the lower leg of r"; "Along r + kM, each such g strikes exactly 2 of every g consecutive copies, one per leg." Stopped at L748-753 (S1 refuted: "(6,2) → 607: 18209 = 131·139") and L881: "(3) and (5) bound the heights of translates and partners, which need not be revealed."
- g11. Class copies in the range (L518-520). Argument: "The count is ≥ 1 on every window lap. Above the window it is 0." Stopped at L755-757 (S2 refuted: "all 41 class copies are struck").
- g12. Exact downward transfer (L533). Argument: a copy j′ below an exposed column with (5j′)² ≡ n² mod M(j′) "is revealed". Stopped at L762 ("S4 ... False for q ≥ 29"), L879 ("the targets reach at most copy 27 ... land on copy 1, where the transfer is vacuous") and L824.
- g13. The stabiliser has no translation (L553, L647). Argument: "The affine stabiliser is exactly {n → un : u ≡ ±1 mod every p in [5, y]}, with no translation."; "No shift by r·(q#/30), r = 1..4, preserves S." Stopped at L565: "A(c') ⊂ A(c) is sufficient for exposure to transfer, and is exactly what the map alone guarantees."
- g14. Transfer cost floor (L569-570, L595, L610-613). Argument: "every translate spans at least ⌊6k*M/y#⌋ laps"; "Every cost is at most X#/2 − 3M." Stopped at the table L610-613 (log10(C_min/(q# − q)) = 60.65, 1308.42, 6409.91 at X_top) and L828-829 (mean cost and k* unproved).
- g15. Ties and forced pairs (L659, L676, L681, L686). Argument: "Tied gears (g | j'² − j²) have equal status on j and j'. Untied gears strike at most one of them."; "For a forced pair, REV(j) ⇒ REV(j')."; "A forced pair never goes upward." Stopped at L833: "no structural rule for when the gears in (q, sh(j')] divide t (measured only for q ≤ 23)"; L903: the caps "apply to forced-tie members, not to revealed copies."
- g16. Survivor classes (L651). Argument: "Class 0 is a survivor but has no copy in the range. Each of the ∏(g−2) − 1 nonzero survivor classes has exactly one copy in the range." Stopped: nothing in the document goes from a survivor class to a revealed copy; S2 and S3 are refuted (L755-761).
- g17. Acting sets within a lap (L619-621). Argument: "A lap splits into exactly 1 + #{primes g > y : Yj + 1 < g² ≤ Yj + y#} acting sets. This is proved for j ≥ 1 at 5 ≤ y ≤ 29." Stopped at L832: "(7b) half (ii) for y ≥ 31. It needs either exact G_31 (3.3·10¹⁰ columns) or a non-counting proof of G_y ≤ 4√(y#)."

---

## Document 3: research/proof/reachability.md, lines 1-681 (whole file)

Title (L1): "Branch R2.a.i.a - THE REACHABILITY LANDSCAPE". Parent (L3): "node R2.a.i (the path taken apart, `research/proof/walk_path.md` and `research/proof/walk_transforms.md`)". Sections: 0 pre-registered (definitions, what counts as a rule, predictions I1-I15, scorecard; L24-171), 1 setup (L175-189), 2 the landscape (L191-277), 3 the islands (L279-316), 4 the landing (L318-392), 5 the interaction (L394-525), 6 mechanism and what holds without exception (L527-589), 7 what is new (L591-630), 8 verdict (L632-661), 9 dead ends (L663-681).

### a. OBJECTS

- a1. The machine and the offset coordinate (L28-30): "Fix a prime `q >= 5`; the machine is `M = {5..q}`. `k_0 = (q^2-1)/6` is the column of `q^2`; the column at **offset** `i` is `k_0 + i` and carries the members `q^2 + 6i - 2` (lower) and `q^2 + 6i` (upper)."
- a2. The tooth rule in the offset coordinate (L30-36): "Gear `g` strikes offset `i` iff q^2 = 2 - 6i (mod g) [lower member] or q^2 = -6i (mod g) [upper member]".
- a3. The quadratic-residue bar (L6-8): "gear `g` can strike offset `i` **for some `q` at all** only if `2 - 6i` or `-6i` is a square mod `g` - the QUADRATIC-RESIDUE BAR. Which gears can ever reach an offset is therefore a property of the offset alone, free of `q`".
- a4. Admissible gear, G(i), Bar(g) (L40-43): "**`g` is ADMISSIBLE at offset `i`** iff `x` or `x + 2` is a **nonzero quadratic residue mod `g`**."; "`G(i)` = the set of admissible gears; `Bar(g)` = the set of offset classes `i mod g` at which `g` is **barred**".
- a5. The depth function lambda (L44-45): "`lambda(i) = sum_g 2 chi_g(i) / (g - 1)`, `chi_g(i)` = how many of the two targets are nonzero residues mod `g`".
- a6. Island, S_B, P_B, rho_B (L46-47): "**island for bound `B`**: an offset `i` barred for **every** gear `5 <= g <= B`. `S_B` = the island set; `P_B = prod_{5<=g<=B} g`; `rho_B` = the island density."
- a7. d and L (L48-49): "`d` = the top gear's forward tooth arc, `d = 2 * 6^{-1} mod q`"; "`L` = the walk length (the first offset `>= 1` no gear strikes)".
- a8. The anchor (L51-52): "The **anchor** 2, 3, 5 is one object: gears 2 and 3 are already inside the column frame, gear 5 is the first gear of the machine and is treated like every other gear here."
- a9. The q-free landscape (L12-13): "the offsets form a **`q`-free landscape**; its low points are **islands** - offsets that no gear up to a bound `B` can ever reach, at any `q`".
- a10. The landscape mirror (L81-82, L268): "`i -> d_g - i (mod g)` (with `d_g = 2 * 6^{-1}`, the gear's own tooth separation)".
- a11. Fully reachable offsets (L75-79, L261-262): "`i = -6t^2`"; "the parent's forced-composite columns `k_0 - 6t^2` (member `(q-6t)(q+6t)`), all behind the walk".
- a12. The two nulls (L333-338): the "naive conditional `P(barred | not struck) = |Bar(g)|/(g-2)`" and the "first-passage computation with every gear independent (`p_g(i) = 2 chi_g(i)/(g-1)`, `pi(i) = prod (1 - p_g)`, `P(L = i) = pi(i) prod_{j<i}(1 - pi(j))`)".
- a13. Free island and the island frame (L129-131, L419-420): an island "struck by no gear at all - hence is an opening, hence `L < d`"; "the island set turns the covering question into: *do the large gears cover a fixed sparse set?*"
- a14. The doubling (L116-118): "the number of residue classes `r = q mod g` in `(Z/g)^*` at which `g` strikes offset `i` is **exactly `2 chi_g(i)`**".
- a15. The smallest interaction (L558-560): "Fix `B = 7`. For every prime `q` there is an offset `i` with `i = 5, 10, 12` or `17 (mod 35)` and `1 <= i < d` such that, for every gear `g` in `(7, q]` and every square root `s` of `-6i` or of `2 - 6i` modulo `g`, `q != +- s (mod g)`."

### b. EXACT LAWS

- b1. N-R1, the bar-size closed form (L200, L206-208, L599-602): "|Bar(g)| = ( g + 1 - chi_g(2) - chi_g(-2) ) / 4", i.e. "(g-1)/4, (g+1)/4, (g+3)/4, (g+1)/4" for g ≡ 1, 3, 5, 7 (mod 8). Status: derived from "the standard character sum `sum_x chi(x(x+2)) = -1`" and "Gauss's second supplement" (L196-204); measured "**0 mismatches over all 2,260 gears.**" (L212); scorecard "CONFIRMED" (L157).
- b2. I2 (L228, L583): "**No gear reaches every offset**: `|Bar(g)| >= 2` for every gear, minimum 2 at `g = 5` and `g = 7`." Bar sets written out for gears 5 to 23 (L218-226). Status: 2,260 gears, 0 exceptions.
- b3. I3 (L257-262): "**Every gear is admissible at `i = -6t^2`, except a gear `g | 6t` with `g != +-1 (mod 8)`.**"; "`2 - 6i` is never a perfect square"; "**0 of the 20,000 forward offsets is admissible for all 2,260 gears**". Status: argument plus measurement; "CONFIRMED" (L159).
- b4. N-R2, the mirror (L268-272, L603-606): "`g = 1 (mod 4)`: `Bar(g)` is **preserved** - **1,125 of 1,125 gears, 0 failures**"; "`g = 3 (mod 4)`: `Bar(g)` is mapped **entirely into the admissible set** - **1,135 of 1,135**." Status: argument ("it multiplies both Legendre symbols by `chi_g(-1)`") plus measurement.
- b5. N-R3, the island system (L284-294, L607-611): "The island count is exactly `prod_{5<=g<=B} |Bar(g)| = 2, 4, 12, 48, 192, 960, 5760`"; densities, first islands, max and min gaps tabulated for B = 5..23. Status: "By iterated CRT ... exact"; "CONFIRMED exactly, all six bounds" (L161).
- b6. I6 (L299, L162): "B = 7 : 5, 10, 12, 17 (mod 35)"; first island past 0 is 5. Status "CONFIRMED exactly".
- b7. N-R6, the doubling (L398-406, L621-624): "cells where the number of striking classes `r = q mod g` differs from `2 chi_g(i)`: **0**; cells with an **odd** number of striking classes: **0**" over "every gear `5..500` and every offset class - **21,531 (gear, offset) cells**". Status: argument ("the square phase forbids an odd count") plus exhaustive check.
- b8. Corollary of the doubling (L408-412): "`sum_i chi_g(i) = g - 1` for every gear (checked, 0 exceptions in the first 60 gears), so **the mean strike rate of gear `g` over all offsets is exactly `2/g`**".
- b9. N-R4 (L438-441, L612-615): "For every prime `q` in `(1487, 20000]` at least one offset `= 5, 10, 12 or 17 (mod 35)` inside `[1, d)` is struck by no gear of `{5..q}` at all." Status: measured, "2,026 primes, 0 exceptions"; "The 17 failures at `B = 7` are exactly 17, 23, 29, 41, 53, 73, 113, 137, 173, 197, 233, 263, 353, 461, 683, 1151, 1487" (L429-433).
- b10. N-R5 (L495-500, L616-620): "every gear `g > B` is coprime to `P_B`, so `g`'s two strike classes mod `g` meet the island classes in exactly the proportion in which they meet all offsets. A large gear therefore strikes **islands at exactly the machine's own rate `2/g`**". Status: "a CRT identity"; measured "to **four significant figures at every `B`**" (L492-493); per-gear "**mean 0.9956**, min 0.8517, max 1.1613" over "the 40 gears `17..199`" and "103,899 island sightings" (L502-504).
- b11. The exact sum crossing 1 (L506-507): "the exact sum `sum_{B<g<=q} 2/g` first exceeds 1 at `q = 53` (`B=7`), `79` (`B=11`), `113` (`B=13`) and `163` (`B=17`)".
- b12. I14 (L513-514): "Gear `g` strikes island `i` iff `q = +- s (mod g)` where `s^2 = -6i` or `s^2 = 2 - 6i (mod g)` - **a condition on `q`, not on the island**." Status: "CONFIRMED as the formulation" (L170).
- b13. The landing is never below the first free island (L453-461, L589): "< L" column "**0**" at B = 7, 11, 13, 17; "2,240 walks (a gate: offsets below `L` are struck)".
- b14. Landing island rates (L322-329): measured "1,510 / 2,260 = **0.6681**", "729 / 2,260 = **0.3226**", "333 / 2,260 = **0.1473**", "217 / 2,260 = **0.0960**" at B = 5, 7, 11, 13; against the order-one null "0.987", "0.930", "0.882", "0.919". Status: measured over 2,260 walks; a rate.
- b15. I9 (L363-366): "**The four smallest `B = 7` islands, `5, 10, 12, 17`, are the four commonest landings and take 472 of 2,260 landings = 20.9%**"; "Landings at offsets `= 1 (mod 5)`: **1**, the degenerate `q = 5`".
- b16. The landscape as a whole (L239-243): "`|G(i)|` ... min **1,623** (`i = 18983`), max **1,768** (`i = 14967`)"; "`lambda(0)`, `|G(0)|` | 1.5595, **1,121** = exactly the gears `= +-1 (mod 8)`"; "variance of `lambda` from gears `<= 13` alone | **0.21801 of 0.25099 = 86.9%**".
- b17. Section 6 table of exception-free statements (L580-589): eight rows, each with range and "**0**" exceptions (bar size; every gear barred somewhere; no forward offset admissible for every gear; mirror; island count; doubling; free B = 7 island in (1487, 20000]; landing never below the first free island).

### c. UNEXPLAINED REGULARITIES

- c1. (L435, L588) N-R4: "above `q = 1487` there are none: 2,026 primes, 0 exceptions." No mechanism; the document names it as the statement "that would have to be proved" (L556).
- c2. (L474-475) "The minimum free-island count at `B = 7` grows with `q` (0, 0, 0, 4, 12 by band): the frame is not merely satisfied, its slack grows."
- c3. (L429-433) The 17 failing primes at B = 7 ("17, 23, 29, 41, 53, 73, 113, 137, 173, 197, 233, 263, 353, 461, 683, 1151, 1487"); no rule is given for which q fail (only q = 53 is explained, L449-451).
- c4. (L339, L354-357) The measured island rate "is **below**" the order-one null "in every case at `B <= 13`" (0.987, 0.930, 0.882, 0.919); the four commonest landings 10, 17, 12, 5 have measured/null 0.85, 0.80, 0.83, 0.80. No mechanism given for the deficit.
- c5. (L328-329) At B = 17 and B = 19: "31 / 2,260 = 0.0137" against null "0.0092", ratio "1.491" and "1.492". Not discussed in the text.
- c6. (L342-343) "the null's mean `L` is 32.3 against the measured 39.2 (the null has no gear-to-gear correlation and so lands slightly early)".
- c7. (L475-478) "The free fraction sits 20-25% **below** the independent-gear product `prod_{B<g<=q}(1 - 2/g)` (0.04984 measured against 0.06299 at `q = 10000..20000`, `B = 7`; 0.07262 against 0.09099 at `B = 13`)".
- c8. (L449) "Only `q = 53` has `L >= d` in the whole sweep (parent P3)".
- c9. (L314-315) "The maximal gap grows faster than the mean (313 against 104 at `B = 13`; 12,882 against 1,684 at `B = 19`)".

### d. OWNER'S WORDS

The document quotes "the brief" and refers to its numbered items; the human is not named. Items attributed to the brief:

- d1. (L98-99) "The brief pre-registers "the landing is a `B = 7` island in more than 90% of walks"." Followed through: tested on all 2,260 walks. Result (L331): "The brief's pre-registration (">90% at `B = 7`") is **refuted**: the figure is 0.3226." Scorecard (L163): "**CONFIRMED, brief REFUTED**".
- d2. (L447-451) "**A correction to the brief.** An all-struck island set does **not** mean the walk runs past `d`: 232 primes have every `B=13` island of `[1,d)` struck and still land well before `d`, because the landing is then a non-island opening." The brief's own wording is not quoted here; the dead-ends list gives it as ""All islands struck implies the walk passes `d`"" (L676).
- d3. (L12-15, and the item numbers at L67, L87, L96, L114, L124, L148) The theory under test and its seven items: "the offsets form a **`q`-free landscape**; its low points are **islands** ...; the walk lands on an island; and the interaction that decides the walk length `L` is between the islands inside `[1, d)` and the large gears that can reach them." Followed through item by item (sections 2 to 6). Outcome (L634): "**FACT, with one candidate reduction; not a route by itself.**"
- d4. (L150-151) Item 7: "Report anything the landscape shows that holds for every `q` in the sweep without exception, with its count." Followed through: table at L580-589 (the scorecard says "seven, listed in section 6", L171; the table has eight rows).
- d5. (L56-60) The rule for what counts as a rule, attributed to "the parents": "(i) a statement about positions or residues, not a rate; (ii) an exact exception count over a stated range; (iii) uniform in `q`. A density, a fitted curve or an average is not a rule." Followed through: rates are "noted and stopped" (L415, L477-478, L630).

### e. CLOSINGS

- e1. (L59-63, L212-214, L242) Classical inputs. Class (iii), outside name: "The classical input is named in one line (Gauss's second supplement)"; "`|G(0)|` ... (agrees exactly; classical, filed)".
- e2. (L413-415) Empirical strike rate over real primes. Class (iii)/(iv): "That is prime equidistribution mod `g` - a rate; noted and stopped."
- e3. (L475-478) Free fraction below the independent-gear product. Class (iii), outside name, and "a rate": "the twin-prime singular-series correction, a rate; stopped."
- e4. (L506-509, L665-669) Counting on the island set. Class (ii) with class (iv): "no counting argument over the island set can force a free island at any `B`. The frame does not buy a counting proof, and it cannot"; dead end: "No choice of `B`, and no sparser `q`-free target set of the same kind, can move a counting argument below 1." Cited: the CRT identity N-R5 and "four-digit agreement at `B = 7, 11, 13, 17`".
- e5. (L552-554) The same closing tied to an existing wall entry. Class (iii), internal label: "This is the same wall the tree records as `docs/novel/cover-half-counter-ladder.md` ("no exposure-only argument bounds `L` uniformly"), met here in the sparsest available coordinates".
- e6. (L345-348, L670-672) Islands as an enrichment effect at the landing. Closed on a measured ratio to a null, no refuting instance: "The landing's island rate is 0.88-0.99 of the order-one first-passage null at `B = 5..13`: there is nothing above order one to explain." Nearest class (iv). (The B = 17, 19 ratios 1.491, 1.492 at L328-329 are not addressed.)
- e7. (L673-675) "`B = 13` or higher as the witness frame." Class (i): "232 primes up to 18,839 have every `B = 13` island of `[1, d)` struck, and 880 have every `B = 17` island struck; only `B = 7` is exception-free above a threshold."
- e8. (L676-678) ""All islands struck implies the walk passes `d`"." Class (i): "False: 232 primes have every `B = 13` island struck and land far below `d`, because the landing is then a non-island opening. The only walk with `L >= d` in the sweep is `q = 53` (parent P3)."
- e9. (L274-277, L679-681) "A global mirror on the landscape." Class (ii) with an instance: "`Bar(g)` is mirror-symmetric only for `g = 1 (mod 4)`; from `B = 7` on the island set has no reflection symmetry."; "the measured island set `{5, 10, 12, 17} mod 35` is indeed not symmetric about `3^{-1} = 12 (mod 35)`."
- e10. (L331, L163) The brief's ">90% at B = 7". Class (i): "the figure is 0.3226."
- e11. (L167, L443) I11. Class (i): "only 7 primes have no `B=13` island in `[1,d)` (`q <= 29`), not 40; the frame is non-vacuous from `q = 31`".
- e12. (L168, L444) I12 at B = 13. Class (i): "232 primes, largest `q = 18839`".
- e13. (L164, L333-334, L347) I8 as posed. Class (i): "the naive conditional is the wrong null (out by 3x at `B=13`)".
- e14. (L522-524) The 29/31 inversion in the smallest-striker table. Closed by a label: "the 29/31 inversion is a 3-sigma sampling wobble in this subsample; the direct rate test of 5.4 shows both gears at `2/g`". Nearest class (iii).
- e15. (L568-576) The smallest interaction. Class (iii), outside name, and class (iv): "formally the same kind of object as the Jacobsthal problem the project already knows, but with `q` as the sifted variable"; "That is the only asymmetry the frame supplies, and 5.4 shows it is not enough: summed, it gives capacity `2 sum 1/g` per target, above 1."
- e16. (L629-630) "`L` tracking the twin-gap null and the free fraction tracking `prod (1-2/g)` are rates, stopped." Class (iv).
- e17. (L634, L659-661) Branch verdict. Class (iii): "**FACT, with one candidate reduction; not a route by itself.**"; "Toward the root: no length lever. The branch produces position facts, an exact closed form and one exact reduction of the covering target, and it stops at the same statement every branch under R2 and R3 stops at."
- e18. (L453-454) First free island against the landing: "it can never be below `L`, since every offset below `L` is struck - a gate, not a finding". Class (ii) (by definition of L).

### f. LOOSE ENDS

- f1. (L556-560) "**The smallest interaction that would have to be proved**" is written out and not attempted.
- f2. (L644-648) N-R4 as "a genuine reduction of what has to be proved - the target no longer depends on `q` - and it is the branch's contribution toward the root." Tested only on primes up to 20000; no later step in the document.
- f3. (L474-475) "its slack grows" (minimum free islands 0, 0, 0, 4, 12 by band): recorded, no follow-up.
- f4. (L429-433) The 17 failing primes at B = 7 are listed; no analysis of the list beyond q = 53.
- f5. (L328-329) The B = 17 and B = 19 rows (measured/null 1.491, 1.492) are tabulated and not discussed.
- f6. (L568-572) "**The unknown has moved.** ... It is a covering statement in `q`-space, not in offset space": recorded as "worth recording"; nothing later uses it.
- f7. (L573-576) "**The target count grows and the per-gear reach does not.** `|S_7 ∩ [1,d)| = 4d/35 + O(1)` grows linearly in `q`, while each gear `g > 7` reaches at most two offsets per period `g` and so at most `2d/g + 2` islands. That is the only asymmetry the frame supplies": recorded; closed by the count at L575-576.
- f8. (L408-409) "`sum_i chi_g(i) = g - 1` for every gear (checked, 0 exceptions in the first 60 gears)": stated for every gear, checked on 60.
- f9. (L186, L514-515) Smallest striker computed only "for `q <= 3000`".
- f10. (L18-19) "Result outputs (untracked): `research/anchor235/r39/results/rl_*.txt`."
- f11. (L171 against L580-589) The scorecard says "seven, listed in section 6"; the section 6 table has eight rows.
- f12. (L342-343) The gap between the null's mean L (32.3) and the measured mean L (39.2) is given a one-clause reason and not tested.

### g. CONSTRUCTION ARGUMENTS

- g1. The bar is absolute (L531-532, L40-42). Argument: "Because `q^2` is a square modulo every gear below `q`, the bar is absolute: no prime `q` whatever can make gear `g` strike a barred offset."; "For a gear `g != q` the value `q^2 mod g` is a nonzero square, so a target `= 0` cannot be met." Stopped at L419-420: "Every striker of an island is a gear `> B`, by the definition of an island. So the island set turns the covering question into: *do the large gears cover a fixed sparse set?*"
- g2. No gear reaches every offset (L228-231). Argument: "`|Bar(g)| >= 2` for every gear"; for gear 5 "the pair `{0,2}` is unreachable at every prime." Stopped at L533-534: "The bar's *relief*, though, is almost all in the first four gears ... because a gear contributes `O(1/g)` to the depth."
- g3. No forward offset is reachable by every gear (L254-264). Argument: "`-6i` is a perfect square iff `i = -6t^2` ..., and `2 - 6i` is never a perfect square (`m^2 = 2 (mod 3)` is unsolvable)." Stopped at L263-264: "So the landscape is one-sided: the guaranteed-blocked offsets lie behind `q^2`, the walk goes forward into the part of the landscape where no offset is reachable by everything."
- g4. The doubling (L398-412). Argument: "Because the phase enters only as the square `q^2`, an admissible target contributes exactly its **two** square roots as classes of `q mod g`"; "the square phase forbids an odd count"; "The bar does not cost the gear any strikes; it concentrates them." Stopped at L413-415: "That is prime equidistribution mod `g` - a rate; noted and stopped."
- g5. Why the landing prefers islands (L335-336, L538-543). Argument: "The landing is not a random missed offset, it is the **first** missed offset, and an offset that more gears are barred from is likelier to be missed by all of them."; "An offset from which four gears are permanently barred starts with those four misses free." Stopped at L346-348 and L542: "it is **entirely the per-gear bar**, with no residue left for an interaction."; "There is no interaction term at the landing."
- g6. Large gears on the island set (L495-500). Argument: "The island set `S_B` is a union of residue classes mod `P_B`, and every gear `g > B` is coprime to `P_B`, so `g`'s two strike classes mod `g` meet the island classes in exactly the proportion in which they meet all offsets." Stopped at L508-509: "The frame does not buy a counting proof, and it cannot: it is scale-free in exactly the wrong way."; L654: "Any route through the islands must therefore use something other than a count".
- g7. The landscape mirror (L268-277). Argument: the map "sends the target pair `(x, x+2)` to `(-(x+2), -x)`, so it multiplies both Legendre symbols by `chi_g(-1)`". Stopped at L276-277: "The period mirror of the machine and the landscape's mirror are different objects."; L680-681: "The period mirror `k -> -k` does not descend to the offset landscape."
- g8. Which large gear strikes an island (L513-514, L524-525). Argument: "Gear `g` strikes island `i` iff `q = +- s (mod g)` ... **a condition on `q`, not on the island**."; "**Nothing decides which gear strikes an island except that gear's own residue condition against `q`.**" Stopped at L562-565: "What the statement asks for is that `q` **avoid a fixed system of at most four residue classes modulo each gear, for at least one member of a fixed set of density `4/35`**."
- g9. Target count against per-gear reach (L573-576). Argument: "each gear `g > 7` reaches at most two offsets per period `g` and so at most `2d/g + 2` islands." Stopped at L575-576: "That is the only asymmetry the frame supplies, and 5.4 shows it is not enough: summed, it gives capacity `2 sum 1/g` per target, above 1."
- g10. Gear 5 and the landing (L365-366, L390). Argument: "gear 5 strikes every other such offset at every `q`"; "The `B = 5` rate is flat at `2/3` (it is fixed by gear 5's three-class law and nothing else)". Stopped at L390-392: "the higher-`B` rates decay slowly, as the first-passage null says they must, because longer walks reach deeper into offsets where the small gears' bar is diluted."
- g11. The first free island cannot precede the landing (L453-454). Argument: "it can never be below `L`, since every offset below `L` is struck". Stopped in the same line: "a gate, not a finding".

---

## Closing block

Lines read, in the order listed:

| file | range in the list | read | chunks |
|---|---|---|---|
| research/proof/range_proof.md | 298-822 | every line 298-822 | 298-477, 478-607, 608-717, 718-822 |
| research/proof/range_two_paths_2026-09-23.md | 1-903 | every line 1-903 | 1-200, 200-399, 399-598, 598-757, 757-903 |
| research/proof/reachability.md | 1-681 | every line 1-681 | 1-170, 170-349, 349-518, 518-682 |

Every line in the lane list was read. Nothing in the list was left unread. Nothing outside the list was read apart from the lane list file itself. Lemma, section and ledger numbers cited from outside the ranges (range_proof.md Sections 1 to 4.6 and Lemmas 1-28, the generality ledger, the parent documents of reachability.md) were not opened and are reported only as the citations they appear as.

Item counts per letter:

| document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1. range_proof.md 298-822 | 41 | 56 | 29 | 3 | 39 | 23 | 17 |
| 2. range_two_paths_2026-09-23.md | 39 | 71 | 22 | 4 | 42 | 32 | 17 |
| 3. reachability.md | 15 | 17 | 9 | 5 | 18 | 12 | 11 |
| total | 95 | 144 | 60 | 12 | 99 | 67 | 45 |

LANE 17 COMPLETE
