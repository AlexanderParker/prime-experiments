# research/proof/range_kernel_2026-09-25.md

## Objects

- a1. Struck copy. L68: "A copy j is struck by g when g ∣ (30j−1)(30j+1)."
- a2. RangeStatement. L119: "`def RangeStatement (q : ℕ) : Prop := ∃ p, q < p ∧ p + 2 ≤ primorial q ∧ p.Prime ∧ (p + 2).Prime`"; L120: "`primorial` is Mathlib's root-level primorial, the product of the primes ≤ q."
- a3. Rev, S_1. L148: "Rev is the set of revealed lower legs. S_1 is the set of revealed missed copies."
- a4. σ(y). L149: "the least prime whose primorial is ≥ y."
- a6. t_r(S), x⁺. L151: "t_r(S) = max{s ∈ S : s + 2 ≤ r#}, and x⁺ is the successor of x in the set."
- a8. tail(r). L153: "tail(r) = Rev ∩ (m_r, r# − 2]."
- a9. Domination and service. L156: "service(M) ⊇ service(R) ⟺ p_R ≤ p_M ≤ σ(p_R+2)# − 2."; L163: "service(R) is the primes in [σ(p_R+2), p_R)".
- a10. Non-dominated set N. L157: "N = ⋃_r tail(r). RANGE ⟺ chain(S_1 ∪ N)."
- a11. Region g and head. L164: "A copy j in region g = [J_g, sh(g′))"; "Case-1 heads are never revealed, because a head's upper leg is g²."
- a12. φ. L172: "The map φ(R) = least S_1 element ≥ p_R".
- a13. Crossing pairs. L176: "Crossing pairs (t_r, t_r⁺)".
- a14. Comb offset. L215: "Take D = J_{g′} − j."
- a15. Moduli and children. L237: "M_P = 30·∏_{7≤h≤P} h. The children of class C (least residue r_C) at row h = P⁺ are r_C + k·M_P for k = 0..h−1."
- a16. Child types. L238-241: "one zero child, k = −r_C·M_P⁻¹ mod h. It can hold only the gear h, which lies in Cap(P); e_h struck children, k = (ε − r_C)·M_P⁻¹ mod h for ε ∈ E_h^k; h−1−e_h escaping children."
- a17. Strike-class counts e_h. L242: "e_h^(1) = 2 + (−7/h) + (−30/h), with e_7^(1) = 0, and e_h^(19) = 2 + (−10/h) + (−3/h)."
- a18. Descendants. L243: "Desc_C(P′) = {n < M_{P′} : n ≡ r_C (mod M_P), and n mod h ∉ {0} ∪ E_h for every P < h ≤ P′}."
- a19. Window. L244-249: "let x = P′ + d_{P′}(D). Then D meets Cap(P′) iff all three hold: x ≡ D (mod M_{P′}); x ≤ max(37, 3P′/2); every prime h in (P′, x) has e_h = 0 or (x−h)² < 2h − B′".
- a20. Doom. L250: "C is doomed ⟺ C ∩ G = ∅ ⟺ every prime g ≡ r_C (mod M_P) has g²+A or g²+B composite."
- a21. Der_int. L303: "Der_int(M)(h) = min{copy c of M : 30c − 1 > h²}, and Der_int ∘ Der_int = Der_int. Since m_O = J and m_D = id, Der_int(O) = Der_int(D) = D."
- a22. Tower P^k. L304: "P^k = (J^k)*O, with J(y) = (y²+c)/30 (c = 29 in case 1, c = 11 in case 19). Column y carries copy J^k(y)."
- a23. P². L308: "P² = {y ≡ ±1, ±11 (mod 30); y ≢ ±4 (mod 9); y ≢ ±11 (mod 25)}, with κ′ = 1 iff y ≡ ±1, ±4 (mod 25)."
- a24. Strike set E^(k)_h. L310: "E^(k)_h = J_29^{−(k−1)}(J_c⁻¹{±30⁻¹}), with |J_c⁻¹(S)| = Σ_{s∈S}(1 + χ_h(30s − c))."
- a25. Pair count N(D). L311: "N(D) = Σ_{x∈E, x′∈E′} [h | D⁴ − 2(u+u′)D² + (u−u′)²], with u = 30x − c and u′ = 30x′ − c′; y = 0 and y = −D are dropped."
- a26. Acting across machines. L312: "g² ≤ 30j+1 (O) → h ≤ x (D) → h ≤ J^(k−1)(y) (P^k)."
- a27. Reach X(g). L313: "X(g) = isqrt((g²+A_g)# − 41)."
- a28. Serving. L314: "[σ(p+2), p) on legs, at every level."
- a29. f_C. L319: "f_C(h) = min{c ∈ C : 30c−1 > h²}".
- a30. C_S. L322: "C_S = O minus {J(h) : h ∈ S}".
- a31. Levels U^(k). L333: "U^(1) = {±1 − c}, U^(k+1) = {30y − 29 : y² ∈ U^(k)}."
- a32. ν(D) and mixed norms. L336-337: "ν(D) = [χ(−A′) = χ(−B′) = 1][h | M_{A′B′}(D)], except at coincidence primes. All six mixed norms M_{A′B′} have degree 16 and are irreducible over Q."
- a33. τ. L342: "τ = ε − c_κ′ (ε = +1 when the lower leg is struck, −1 when the upper leg is struck)."
- a34. Seeds. L343: "The seeds are ±30⁻¹ in branch 1 and the y with y² ≡ −10 or −12 in branch 19."
- a35. Chain reading. L351: "chain read as an unbounded sequence in which every member has a successor".
- a36. Shape-only model. L274: "A shape-only model up to 2·10⁶ (44,520 pairs)"; V_X named, not defined. Used without a definition in this file: Cap(P), λ(g), Esc(P), G, G_{>P}, J_g, sh(g′), O, D (the machines), S_k, Δ_i, u_i, B2, B5(d), B9, A4, D8.

## Laws, each with its status

Kernel, RangeCopies (L18-64). Status: Lean, "Build completed successfully (3010 jobs)", "Sorry: none" (L50-51):
- b1. `copy_product`, `copy_strike_iff`, `copy_strike_iff_legs` (L23-25).
- b2. `minus_leg_iff_mod`, `plus_leg_iff_mod`, `copy_strike_class` (L28-30).
- b3. Four leg rules `leg_minus_minus`, `leg_plus_plus`, `leg_minus_plus`, `leg_plus_minus` (L33-36): "g ∣ 30 * (j + D) - 1 ↔ g ∣ D"; "↔ g ∣ 15 * D + 1"; "↔ g ∣ 15 * D - 1".
- b4. `copy_leg_rule` (L39): two struck copies at distance D give "g ∣ D ∨ g ∣ 15 * D - 1 ∨ g ∣ 15 * D + 1".
- b5. `exists_leg_minus`, `exists_leg_plus`, `copy_leg_rule_converse`, `copy_pair_iff` (L42-45); L62: "(d) is proved in full, with the extra bound 1 ≤ j < g."
Kernel, RangeLocator (L66-90).
- b6. `class_meets_every_residue`, `class_residues_distinct` (L71-72).
- b7. `locator_closure_minus`, `locator_closure`, `locator_closure_contra` (L74-76): a class r mod N with g ∤ N holds a struck copy within k < g; contrapositive gives g ∣ N.
- b8. `locator_modulus`, `locator_modulus_prod`, `locator_modulus_le` (L77-79): "(∏ p ∈ (Finset.Icc 7 X).filter Nat.Prime, p) ∣ N"; "≤ N". Kernel, RangeMissed (L92-114). Status: Lean, 0 errors, 0 warnings (L107):
- b9. `prime_ge7_mod`, `sq_mod30_cases`, `sq_mod30_exactly_one` (L95-97): "g ^ 2 % 30 = 1 ∨ g ^ 2 % 30 = 19".
- b10. `missed_copy_legs_case1`, `missed_copy_legs_case19`, `missed_copy_legs` (L98-100).
- b11. `dvd_of_dvd_sq_add`, `gear_misses_own_copy` (L101-102).
- b12. `larger_gear_sq`, `no_larger_gear_acts` (L103-104): "g ^ 2 + 30 < h ^ 2". Kernel, RangeHandoff (L116-141). Status: Lean, "(3018 jobs) with 0 errors and 0 warnings" (L132):
- b13. `range_implies_unbounded` (L123). L137: "(a) is an implication whose hypothesis is the open range statement; this is intended".
- b14. `twin_serves`, `serves_interval_of_le`, `serves_interval` (L124-126).
- b15. `primorial_seven`, `small_cases` (witness p = 29), `small_case_7..17` (L127-129). L139: "The same witness p = 29 would work up to q = 28."
2.1 (L145-232):
- b16. Formulas (L156-160): domination; "RANGE ⟺ chain(S_1 ∪ N)"; crossing form "chain(S) ⟺ s_0 + 2 ≤ 210 and t_r(S)⁺ + 2 ≤ t_r(S)# for every prime r ≥ 7"; two-copy cover; "Given RANGE: chain(S_1) ⟺ m_r⁺ + 2 ≤ m_r# at every r with tail(r) ≠ ∅."
- b17. Standing 1, domination criterion (L163). PROVED. "Check: all revealed R < 5000 against revealed M < 150000, 21,918 pairs, 0 mismatches."
- b18. Standing 2, region and c_{g′} (L164-166). PROVED. "is revealed ⟺ no prime in 7..g divides either leg"; checks "gears 7..3001: 302,422 copies, 0 mismatches"; "the only uncovered j are the 484 case-1 heads."
- b19. Standing 3, direction lemma (L167-171). PROVED. Measured failures "region 709 (17#), region 3109 (19#), region 14929 (23#). There are none at 11# or 13#."
- b20. Standing 4, non-dominated set (L172-174). PROVED. "The map φ(R) = least S_1 element ≥ p_R preserves service exactly off N."; least tail copy by r listed for r = 7..43.
- b21. Standing 5, two-copy cover law (L175). PROVED. "The hand-off m_r⁺ + 2 ≤ m_r# already forces m_r > r."
- b22. Standing 6, crossing form (L176-189). "PROVED for sets of primes ≥ 29; {5, 43, 83} is outside the scope." Crossing pairs listed r = 7..43.
- b23. Standing 7 (L190-202). "RANGE forces the S_1 hand-off at every non-live anchor. PROVED." Anchors m_r → m_r⁺ listed for r = 7..43.
- b24. Standing 8, repaired converse-failure form (L203-204). PROVED. "RANGE ∧ ¬chain(S_1) ⟺ RANGE ∧ (S_1 finite ∨ ∃ consecutive (m, m⁺) in S_1 with m < σ(m⁺+2) ≤ v(m))."
- b25. Standing 9, witnesses at a live anchor (L205-207). PARTIAL. "At a live anchor, t_r witnesses every q in [m_r, t_r)."
- b26. Comb sign, fixed (L215). PROVED. "If h divides the lower leg of c_{g′}, copy j is struck by h exactly when D ≡ 0 or +15⁻¹ (mod h). If h divides the upper leg, the rule is D ≡ 0 or −15⁻¹."
2.2 (L234-298):
- b27. T1 (L255-257). PROVED. "The children take each residue mod h once, split 1 zero / e_h struck / h−1−e_h escaping ... The e_h formula holds with the single exception e_7^(1) = 0."; class sizes |Esc| for levels 7..23.
- b28. T2 (L258). PROVED. "the set is non-empty, and only non-emptiness is used downstream."
- b29. W (L259-262). "PROVED from B2 and B5(d). W2 is redundant given W1 and W3." Measurements: Cap(7..29); "λ(g) > 2g/3 for 41 ≤ g ≤ 10⁷"; exceptions g = 7, 11, 13, 23, 37 with λ = 0, 0, 7, 13, 23.
- b30. D1 (L263-269). PROVED. Four equivalent forms of doom; "A member chain ends at a zero child or at a struck child, with no third ending."
- b31. D2 (L270). PROVED. "Non-doom is inherited upward and doom downward."
- b32. D3 (L271). PROVED. "x(x²+A)(x²+B) has no fixed prime divisor on any escape class, and both leg polynomials are irreducible. Esc_k(P) is exactly the set of admissible case-k classes."
- b33. D4 (L272). "PROVED (imports Dirichlet)."
- b36. R (L275). PROVED (an equivalence). "No class is doomed ⟺ every Esc_k(P) class contains a prime g with g²+A_k and g²+B_k both prime ⟺ every class contains infinitely many such g."
- b37. Doom formulas (L250-252): "Some class is doomed ⟺ some class holds only finitely many revealed gears."; "No class is doomed ⟺ G_{>P} → Esc(P) is onto for every P."
2.3 (L300-374):
- b38. Standing 1-3 (L317-324). PROVED. "Der_int(O) = D"; "Der_int(D) = D"; "Der_int(M) = f_C ... and Der_int ∘ Der_int = Der_int for every machine"; (i), (ii); "D is the pointwise least fixed point, not the only one"; "D is the unique fixed point whose lower leg at every column h lies in (h², h²+30)."
- b39. Standing 4, P^k columns (L325). PROVED. "P² is 32 classes mod 450 and P³ is 128 classes mod 6750, with every fibre of J of size 4."
- b40. Standing 5, fixed columns (L326). PROVED. "J(y) < y exactly at y = 7, 11, 13, 17, 19, 23."
- b41. Standing 6, level-2 per-leg rule (L327-329). "PROVED as stated."
- b42. Standing 7, class-count sequence (L330-332). "PROVED as stated." "{2} → {0,2,4} → {0,2,4,6,8} → {0,2,…,16}, always even and at most 2^(k+1)."
- b43. Standing 8, pair rule, level form (L333). PROVED. "Check: 17,872 cases at levels 1 and 2, 0 failures."
- b44. Standing 9, level-2 pair rule over Q (L334-337).
- b45. Standing 12, acting (L340-341). PROVED. "h acts on column y of P^k iff h ≤ J^(k−1)(y), and a prime h = J^(k−1)(y) never strikes that column. The only exception, counting gear 5, is gear 5 at column 1 of every level".
- b46. Standing 13, separation identities (L342). PROVED.
- b47. Standing 14, persistence (L343-349). PROVED. Seed-period lists.
- b48. Standing 15, reach (L350). PROVED. "J(y′) ≤ X(g) with X(1) = 80434 and X(7) = 43849291330."
- b49. Standing 16 (L351). PROVED. "Chain is upward-closed ..., and S_k ⊆ S_(k−1)."
- b50. Standing 17, slack step (L352). PROVED.
- b51. Standing 18, range as a power, repaired (L353-354). PROVED. "The period of P^k is 15^(k−1)·q#. Every range column y of P^k satisfies y^(2^k) < 30^(2^k − 2)·q#."
- b52. Standing 19 (L355). "The orbit is O → D → D, D is the least fixed point, and acting stays diagonal along that orbit."
2.4 spot checks (L376-407), status: measured, rerun "from raw divisibility and trial division":
- b53. spot_a (L381-389): "Revealed-by-definition equals both-legs-prime for j ≤ 20000, 0 mismatches"; "Domination criterion: 4,966 pairs, 0 mismatches"; "No revealed j ≥ 2 lies outside the region of its top acting gear (j ≤ 20000)."
- b54. spot_b (L392-403): "The e_h formula matches raw unit roots for all 427 rows 7..2999 in both cases, 0 mismatches"; "Escape at level λ(g) equals 'c_g revealed' for gears 7..2999, 0 mismatches"; "Der_int(O) = J for the first 20000 lattice h."
- b55. spot_c (L406-407): "All 208 level-11 escape classes (144 in case 1, 64 in case 19) hold a revealed gear below 3·10⁶. The largest least revealed gear is 1,553,537".

## Regularities whose mechanism is open

- c1. L171: direction-lemma bracket failures "region 709 (17#), region 3109 (19#), region 14929 (23#). There are none at 11# or 13#."
- c2. L174, L189: "'t_r is not a missed copy' is a MEASUREMENT for r = 11..43 only."; "t_r is a missed copy only at r = 7, and t_r⁺ ≠ m_r⁺ for every r = 7..43 (measured)."
- c3. L202, L223: "tail(7) is empty and tail(r) is non-empty for r = 11..43"; "none has an empty tail."
- c4. L202: "Within J ≤ 10⁷, the live pairs are exactly the 5 straddling pairs."
- c5. L261-262: "λ(g) > 2g/3 for 41 ≤ g ≤ 10⁷. The formula exceptions are g = 7, 11, 13, 23 and 37, with λ = 0, 0, 7, 13 and 23."
- c6. L270: "Every class holds a revealed gear at levels 13 (1,952 classes) and 17 (28,352 classes). The largest least witnesses are 21,974,021 and 1,018,572,719; these are measurements."
- c7. L406-407: all 208 level-11 escape classes hold a revealed gear below 3·10⁶.
- c8. L274: the shape-only model "strikes every gear in 13..2·10⁶ before its cap."
- c9. L284: "no doomed class was found."
- c10. L361: "S_3 has no gear member with y ≤ 2·10⁵ (BPSW)."
- c11. L382: "No c_g is revealed for g in 17..73."
- c12. L331-332: first primes for each level-3 class count, both branches; every even value 0..16 occurs (L358: that every even value occurs at every level "is open").
- c13. L359: "The coincidence primes of the level-2 mixed norms (53, 631, 883 below 1000, all cross-κ′) are not characterised."
- c14. L344-347: seed-period-1 and period-2 lists (branch 1: {11, 13, 29, 31, 67, 79}, {37, 22573, 76091}; branch 19: {11, 13, 23, 37, 853}, {103, 8287, 851689}); closed forms only for periods 1 and 2 (L360).

## Construction arguments

- g1. Leg rules (L33-36, L56): "same-sign legs give g | D; minus of j with plus of j+D gives 2(15D+1); plus of j with minus of j+D, D ≥ 1, gives 2(15D−1)." Completed (kernel b3-b5).
- g2. L54: "j ≥ 1 in (b) and (c) is genuinely needed, because the minus leg is 0 in ℕ at j = 0."; L57: "a leg equal to g counts: g = 29 strikes copy 1."
- g3. Locator closure (L71-79): a class r mod N with g ∤ N meets every residue mod g within k < g, so it holds a struck copy; if no copy of the class is struck by any gear 7..X then the product of those gears divides N. Completed (kernel b6-b8). L86: "¬ g ∣ N already rules out N = 0, and 30j ≡ 1 (mod g) forces j ≥ 1."
- g4. Missed copy (L102-104): the gear misses its own copy; a larger gear's square is above it: "g ^ 2 + 30 < h ^ 2"; L111: "L/h < h already follows from L ≤ g²+30 < h²." Completed (kernel b11-b12).
- g5. L164: "Case-1 heads are never revealed, because a head's upper leg is g²."
- g6. L163: "service(R) is the primes in [σ(p_R+2), p_R), and σ is monotone."
- g8. L175: "The hand-off m_r⁺ + 2 ≤ m_r# already forces m_r > r."
- g9. Converse attempt (L205-207): "At a live anchor, t_r witnesses every q in [m_r, t_r). The only RANGE chain inequality with m_r⁺ as successor is σ(m_r⁺+2) ≤ v(m_r), and v(m_r) > m_r. So the S_1 hand-off σ(m_r⁺+2) ≤ m_r is not one of RANGE's chain inequalities." Exact stop: L220-221 "The converse RANGE ⇒ chain(S_1) is open"; "No statement produces a revealed missed copy in (r# − 2, m_r# − 2] from revealed tail or head copies."
- g10. L216: copy 8 "is covered by c_13 = [7, 179) and c_79 = [13, 6269) together, and by neither alone."
- g11. Children (L239, L255): "one zero child ... It can hold only the gear h, which lies in Cap(P)"; "The children take each residue mod h once ... A struck child's gears are > h, and h strikes their c_g."
- g12. D1 (L269): "A prime member lies in Cap(P′) at every prime P′ in [max(P, λ(n)), n) and has one outcome there. A member chain ends at a zero child or at a struck child, with no third ending."
- g13. D2 (L270): "Non-doom is inherited upward and doom downward."
- g14. D4 (L272): "For every finite row set H there is a subclass free of H that holds infinitely many gears. So doom has no finite-row certificate".
- g16. D6 (L274): shape-only model. Exact stop: "By König, an infinite model exists iff V_X ≠ ∅ for every X; this is the Hall-type supply statement, and it is open."
- g17. R (L275, L284): doom reduces to R. Exact stop: "The simplest part, infinitely many primes g²+A with g prime, is open here."
- g18. Window (L281): "a class meets a window at most at its least residue, and the meeting certifies only that member."
- g19. Fixed columns (L309, L326): "The fixed columns are 1 and 29, because 30(J(y) − y) = (y−1)(y−29)."; "In case 19 the discriminant 856 is not a square."
- g20. Derivation (L317-323): "For every lattice h, the least j with 30j−1 > h² is J(h)."; "Der_int ∘ Der_int = Der_int for every machine; the increasing-legs hypothesis is not needed."; "D is the unique fixed point whose lower leg at every column h lies in (h², h²+30)."
- g22. Persistence (L343, L348): "The sequence k → E^(k)_h is eventually periodic, and h strikes at every level iff a seed lies on a J_29-cycle mod h."; "Any 2-cycle needs (−11/h) = 1." Stop: L360 closed forms only for seed periods 1 and 2.
- g23. Slack step (L352): "u_{i+2} < p_{i+1}·u_{i+1} implies Δ_{i+1} > Δ_i. A D-column g ≤ p_{i+1} with p_{i+1} > 15 gives u_{i+2} < p_{i+1}(p_{i+1}+2)."
- g24. Range as a power (L353): "The period of P^k is 15^(k−1)·q#. Every range column y of P^k satisfies y^(2^k) < 30^(2^k − 2)·q#." Exact stop: L354 the ratio "holds only as a limit in q"; L370 "falls in the excluded counting class."
- g25. Chain down the tower (L351): "Chain is upward-closed ..., and S_k ⊆ S_(k−1)." Exact stop: L361 "The converse arrows chain(S_(k−1)) ⇒ chain(S_k) were not addressed."
---

## The owner's words

No sentence in this file is attributed to the owner. References to requests, the spec and the working rules (wording of the requests is not quoted):

## Open leads

- f1. L220: "The converse RANGE ⇒ chain(S_1) is open. It is reduced to the S_1 hand-offs at live anchors. Whether RANGE excludes a finite S_1 is also open".
- f2. L221: no statement produces a revealed missed copy in (r# − 2, m_r# − 2] from tail or head copies.
- f3. L222: "Independence rests on instances only ... not on a residue-level theorem. The fixed-K version (via D8 and Shiu) was not attempted."
- f5. L224: "The same-machine lemma was raw-checked for gears ≤ 883 only."
- f6. L284: "'No class is doomed' is open, and no doomed class was found."
- f7. L285: "'Non-integer paths meet windows only finitely often' is unresolved. It would imply that some class is doomed."
- f8. L286: "The infinite shape model is open."
- f9. L287: "Whether tree shape plus window are consistent with doom at all heights, and whether doom depends on E_h at a fixed acting bound, are both open."
- f10. L288: B9 level 19 not re-run, level 23 not run.
- f11. L289: "is there a class whose only revealed gear is P⁺?"
- f12. L358: "Class counts at levels k ≥ 4 were not computed. That every even value up to 2^(k+1) occurs at every level is open".
- f13. L359: "Pair rule at level ≥ 3 is given only in level form"; coincidence primes "are not characterised."
- f14. L360: "Persistence closed forms exist only for seed periods 1 and 2, and the lists stop at 2000."
- f15. L361: converse arrows chain(S_(k−1)) ⇒ chain(S_k) not addressed.
- f16. L362: "Der_int(P²): its class counts and pair rule have not been derived."
- f17. L363: the O-shaped range on D's own period "was only named."
- f18. L364: "Level-3 raw checks are limited: strike sets for h ≤ 139 and the pair lemma for h ≤ 79."
- f19. L205: standing 9 is PARTIAL; L274: D6 is PARTIAL.
- f20. L8, L16: "the four .lean files are untracked and lakefile.toml is modified. Nothing was committed."; "Lean was not rebuilt."
- f21. L113: "no single theorem assembles the missed-copy law".
