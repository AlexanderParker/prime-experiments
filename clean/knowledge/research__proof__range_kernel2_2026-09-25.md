# research/proof/range_kernel2_2026-09-25.md

## Objects

- a1. Columns. L6: "Column n holds (6n − 1, 6n + 1)."
- a2. Strikes. L7: "Gear g (a prime ≥ 5) strikes column n iff g divides 6n − 1 or 6n + 1."
- a3. Machine q. L8: "The gears 5..q. Its period is q# and its RANGE is that whole period."
- a4. Copies. L9: "Copy j is (30j − 1, 30j + 1). Gear g strikes copy j iff j ≡ ±30⁻¹ (mod g)."
- a5. Acting. L10: "g acts on copy j iff g² ≤ 30j + 1."
- a6. Revealed. L11: "A copy j ≥ 1 is revealed when both legs are prime."
- a7. Range statement at q, RANGE. L12: "Some copy with 30j − 1 > q and 30j + 1 ≤ q# is revealed. RANGE is the range statement at every q."
- a8. Cases. L13: "(A, B) = (28, 30) in case 1 (g² ≡ 1 mod 30) and (10, 12) in case 19 (g² ≡ 19 mod 30)."
Kernel definitions:
- a9. MissedOffsets, missedA, missedB. L29-31: "`MissedOffsets g A B := (g^2 % 30 = 1 ∧ A = 28 ∧ B = 30) ∨ (g^2 % 30 = 19 ∧ A = 10 ∧ B = 12)`"; "`missedA g := if g^2 % 30 = 1 then 28 else 10`"; "`missedB g := if g^2 % 30 = 1 then 30 else 12`".
- a10. J1, J19. L65-66: "`J1 y := (y^2 + 29)/30`"; "`J19 y := (y^2 + 11)/30`".
- a11. Chain hypotheses (C). L92-96: "p : ℕ → ℕ with StrictMono p; ∀ k, (p k).Prime and ∀ k, (p k + 2).Prime; p 0 = 29; ∀ k, p (k+1) + 2 ≤ primorial (p k)". 2A terms (L133-143):
- a12. Rev. L134: "the lower legs of revealed copies."
- a13. S_1. L135: "the lower legs of revealed missed copies."
- a14. m_r, g_r. L137: "m_r = max{m ∈ S_1 : m + 2 ≤ r#}, and g_r is its gear."
- a15. tail(r), live. L138: "tail(r) = Rev ∩ (m_r, r# − 2]. r is live when tail(r) ≠ ∅."
- a16. v(m). L139: "v(m) = max{p ∈ Rev : p < m⁺}."
- a17. σ(y). L140: "the least prime with σ(y)# ≥ y."
- a18. Anc(m). L141: "the primes in [σ(m+2), σ(m⁺+2))."
- a19. t_r(S). L142: "t_r(S) = max{s ∈ S : s + 2 ≤ r#}."
- a20. x⁺ and (h−). L136: "the next member of the set in question"; L143: "the prime before h."
- a21. Top anchor. L170: "r = max Anc(m_r), the top anchor."
- a22. Service interval. L179: "service [σ(p+2), p)".
- a23. shelf(v). L204: "shelf(v) is the largest prime g with g² ≤ v + 2."
- a24. Base-6 missed column and S_1⁽⁶⁾. L156: "The missed column is (g² + 4, g² + 6), and 5 divides (g² + 4)(g² + 6) for every g ≥ 7. S_1⁽⁶⁾ = {29}."
- a25. Fixed row. L157: "Row f kills every unit class of (x² + a)(x² + a + 2)".
- a26. Synthetic set. L223: "S = {59, 149, 179, c_h0}, with h0 = 88317167310118487253308991274873222475549". 2B terms (L267-290):
- a27. J. L268: "J(y) = (y² + 29)/30 on the case-1 columns, y mod 30 ∈ {1, 11, 19, 29}."
- a28. L_0, L_k. L269: "L_0 is the odd integers, and L_k = {y : y, …, J^(k−1)(y) are all case-1 columns}."
- a29. delta(y). L270: "the least k with J^k(y) not a case-1 column."
- a30. pdepth(y). L271: "the largest m with y ∈ P^m."
- a31. Z_h. L272: "Z_h = {x mod h : x² ≡ −28 or −30 (mod h)}."
- a32. Tower, repaired form. L275: "P^(k+1) = {y ∈ L_k : gcd(J^k(y), 15) = 1}."
- a33. Limit L. L276: "L = ∩_k cl(P^k) = Z_2^× × ι⁻¹({1, 4, 11, 14}^ℕ) ⊂ Z_2 × Z_3 × Z_5."
- a34. ι. L277: "ι(y) = (J^k(y) mod 15)_{k≥0}, and ι∘J = shift∘ι."
- a35. s_a. L280: "s_a(z) = √(30z − 29) taking the root ≡ a (mod 15)."
- a36. E^(k)_h. L286: "E^(k)_h = J_29^(−(k−1))(Z_h)."
- a37. K_h. L312: "K_h = 1 + the longest backward chain when Z_h ≠ ∅."
- a38. W. L342: "Whether W is empty, that is, whether L ∩ ℕ is exactly {1, 29} or is infinite."
- a39. Orbit chain. L288-290: "p_(k+1) + 2 = x_k² + 30 or x_k² + 12".

## Laws, each with its status

Kernel (Lean, namespace RangeLine; L19: "none is in defaultTargets. All three files are untracked"; L22: "grep for sorry, admit, axiom and native_decide over all seven Range*.lean files: no matches"):
- b1. `legs_coprime_30` (L34). Kernel. "Both g² + A and g² + B are odd, have mod 3 ≠ 0, have mod 5 ≠ 0, and are Coprime to 30. It needs only the offsets, not g prime or g ≥ 7."
- b2. `composite_leg_small_factor` (L35). Kernel. "Concludes ∃ h, h.Prime ∧ 7 ≤ h ∧ h < g ∧ h ∣ L."
- b3. `missed_copy_revealed_iff` (L36), with `_case1` and `_case19` (L37-38). Kernel. "((g^2+A).Prime ∧ (g^2+B).Prime) ↔ ¬ ∃ h, h.Prime ∧ 7 ≤ h ∧ h < g ∧ (h ∣ g^2+A ∨ h ∣ g^2+B)."
- b4. Helpers (L41-46): missedOffsets_missed, legs_mod30 ("the legs are ≡ 29 and ≡ 1 mod 30"), mod30_unit_facts, prime_dvd_ge7, leg_le ("each leg ≤ g² + 30"), gear_not_dvd_leg. Kernel. Build L48: "Built RangeMissedReveal (141s) ... 0 errors and 0 warnings"; axioms L52.
- b5. `J1_exact`, `J19_exact` (L69). Kernel. "30·J1 y = y² + 29"; "30·J19 y = y² + 11".
- b6. `copy_map_on_gear` (L70). Kernel.
- b7. `J1_fixed_identity`, `J1_fixed_iff` (L71). Kernel. "30·((J1 y : ℤ) − y) = (y − 1)(y − 29)"; "J1 y = y ↔ y = 1 ∨ y = 29."
- b8. `sq_add_eleven_ne`, `J19_no_fixed` (L72). Kernel. "y² + 11 ≠ 30y for every natural y"; "J19 y ≠ y."
- b9. `J1_strictMono`, `J19_strictMono`, `J1_strictMonoOn`, `J19_strictMonoOn` (L73). Kernel.
- b10. `J19_lt_self_iff`, `J19_lt_self_list`, `J1_lt_self_iff`, `J1_lt_self_list` (L75-78). Kernel. "(y² % 30 = 19 ∧ J19 y < y) ↔ y ∈ {7, 13, 17, 23}"; "(y² % 30 = 1 ∧ J1 y < y) ↔ y ∈ {11, 19}."
- b11. `primorial_le_of_le` (L99). Kernel. "This restates Mathlib's primorial_mono."
- b12. `chain_implies_range_all` (L100-102). Kernel. "(C) : ∀ q, 7 ≤ q → RangeStatement q".
- b13. `chain_implies_range` (L103). Kernel.
- b14. `chain_implies_unbounded` (L104). Kernel. "(C) : ∀ N, ∃ r, N < r ∧ r.Prime ∧ (r+2).Prime. It composes chain_implies_range with range_implies_unbounded."
- b15. Kernel summary (L117-125). "Kernel-proved: strike and leg rules on copies; the locator closure; the missed-copy legs; range_implies_unbounded, twin_serves, serves_interval; the missed-copy reveal rule (both legs prime ⇔ no prime 7 ≤ h < g divides a leg); the J1/J19 fixed-point, monotonicity and below-self lists; chain ⇒ RANGE ⇒ twin primes unbounded". "Remains a hypothesis in Lean: RANGE itself, in its RangeStatement form (any twin pair in (q, q#])."
2A formulas and PROVED items:
- b16. F1 (L147-149). "Given RANGE, chain(S_1) ⇔ m_r > r at every prime r ≥ 7 with tail(r) ≠ ∅", with the two equivalent readings. Status: proved (items 2 and 8, L164-167, L187).
- b17. F2 (L150-153). Pair form: "(g⁺)² + B⁺ ≤ (g² + A)#" ⇔ "g² + A ≥ σ((g⁺)² + B⁺)" ⇔ "g² + A > max{r : g² + B ≤ r# < (g⁺)² + B⁺}". Status: proved (item 1); measured: "The three pair forms agree on all 327 consecutive pairs" (L221).
- b18. F3 (L154). "Failure at r ⇔ g_r² + A ≤ r, and then (g_r⁺)² + B > r#. So m_r ≤ r and m_r⁺ + 2 > r#: the anchor pair straddles the whole of (r, r# − 2]." Status: proved (item 3, L172-173).
- b19. F4 transport (L155). "c_h ∈ S_1 ⇔ some (p, p+2) ∈ Rev has p > h and p ≡ h² + A_h (mod (h−)#). For h > r (h ≥ 11), this class meets (r, r# − 2] only in c_h." Status: proved (item 5, L182-185); measured: 525 (r, h) cases, 0 other class members (L228).
- b21. F6 fixed row (L157). "Row f kills every unit class of (x² + a)(x² + a + 2) ⇔ (f = 5, a ≡ 4) or (f = 3, a ≡ 0 or 2). f = 2, a odd, is excluded because 2 divides the base. This never applies in base 30." Status: PROVED item 7 (L186) "by an exact residue argument"; measured for primes f ≤ 397 (L235).
- b22. PROVED 1, crossing and pair forms (L161-163). "chain(S) ⇔ S meets (r, r# − 2] at every prime r ≥ 7 ⇔ t_r(S) > r at every prime r ≥ 7"; "m⁺ + 2 ≤ m# ⇔ m ≥ σ(m⁺ + 2) ⇔ Anc(m) = ∅ or m > max Anc(m)."
- b23. PROVED 2, live anchors (L164-167). "RANGE(r) with tail(r) empty implies m_r > r."; "Given RANGE, chain(S_1) ⇔ m_r > r at every live r."
- b24. PROVED 3, when m_r⁺ exists (L168-174). "The only chain inequality of RANGE with m_r⁺ as successor is v(m_r) ≥ σ(m_r⁺ + 2)."; "σ(m_r⁺ + 2) = nextprime(max Anc(m_r)). This equals r⁺ iff r = max Anc(m_r)"; "A failure at r is also a failure at every r' ∈ Anc(m_r) with r' ≥ r."; "(g_r⁺)² + B = m_r⁺ + 2 > r# at every r, failing or not."; "m_r = c_{g_r}, and failure ⇔ g_r² + A ≤ r."
- b25. PROVED 4, copies between the anchors (L175-181), clauses (a)-(d).
- b26. PROVED 5, transport (L182-185).
- b27. PROVED 8 (L187). "Given RANGE, chain(S_1) ⇔ no live r has m_r ≤ r." (The PROVED list runs 1, 2, 3, 4, 5, 7, 8; there is no item 6 in the text, L161-187.)
2A MEASURED (L189-235), each with its exact range:
- b28. Tails (L190): "tail(7) = ∅: the only copy in (179, 208] is 209 = 11·19. tail(r) ≠ ∅ at every r = 11..61. m_r > r at r = 7..61."
- b29. Least tail copies at r = 47, 53, 59, 61 (L191).
- b30. Anchors at r = 47..61 (L192-199), table of g_r → g_r⁺, m_r → m_r⁺ and struck primes strictly between (39, 799, 923, 848); intermediate-gear totals for r = 7..61 (L201) "These are check sizes, not results."
- b31. v(m_r) at r = 47..61 (L202): "At every r = 7..61, v(m_r) + 2 > r# and shelf(v(m_r)) > isqrt(r#)." L203: "This clause was labelled PROVED in (4) and is now MEASURED."
- b32. Anchor pattern (L205-209).
- b33. Log ratios (L210): "0.970129 at r = 7, 0.945885 to 0.999904 at r = 13..37, and ≥ 0.99996 at r ≥ 41."
- b34. Exhaustive tails at r = 7..23 (L211-219), table; "0 tail shelves outside [g_r, isqrt r#], 0 position-1 or head copies, and 0 exceptions to service containment at the top anchors 11..23."
- b35. S_1 and C7 (L220-222): "Gears ≤ 2·10⁵ give 328 revealed gears (233 case 1, 95 case 19)."; C7 with the 14 gears listed.
- b37. Transport (L228): "525 (r, h) cases (r ≤ 61, h ∈ (r, 199]) gave 0 class members in (r, r# − 2] other than c_h. Among h = 7..43, revealed members exist exactly for h = 7, 11, 13."
- b38. Bases 2, 6, 30 (L229-234): offsets; revealed missed gears "1 (3 → 11), 1 (5 → 29), 328"; "0 gears escape row 3 (base 2) or row 5 (base 6)"; base 6 rows; least RANGE₆ witnesses.
- b39. Fixed-row kills (L235): "For primes f ≤ 397, the full kills are exactly (2,1), (3,0), (3,2), (5,4)."
2B formulas and established items:
- b40. Tower membership, repaired gcd form (L275, L293). "Raw P^(k+1) has 8, 32, 128, 512, 2048 classes for k = 0..4, and the gcd form equals raw at every k." Status: Established.
- b41. Limit formula (L276-278) and interleaving "P¹ ⊇ L_1 ⊇ P² ⊇ L_2 ⊇ …". Status: listed under Formulas.
- b42. Periodicity and fibre (L294-297). PROVED. "J: P^(m+1) → P^m is onto, with every fibre of size 4. The class count 2^(2k+1) follows"; "For m ≥ 2 every class is case 1. Case rule over all columns below 10⁶: 133,333 case-1 and 133,333 case-19 columns, 0 failures."
- b43. Next-digit law (L279, L298-300). PROVED. "J(y + 15^k s) ≡ J(y) + 15^(k−1)·y·s (mod 15^k), then induction."; "exactly 4^k odd depth-k reps below 2·15^k, and each word of {1, 11, 19, 29}^k occurs once."
- b44. Inverse formula (L280).
- b45. Distance to the fixed point (L281-283): "p = 3, 5 repel: |J(y) − 1|_p = p·min(|y − 1|_p, |y + 1|_p)."; "p = 2 is neutral on 1 + 4Z_2".
- b46. Fixed points in L_15 and 2-cycles (L284-285): "1, 29, ω_19 and ω_11"; "−15 ± 8√−11, the roots of y² + 30y + 929 = 0."
- b47. Mixed fixed points (L302-306). Established. Includes "The only real periodic points are 1 and 29".
- b48. 2-adic (L307-310). Established. "exact periods in Z_2 are powers of 2"; "Φ_2 and Φ_4 have no 2-adic roots."
- b49. Strike rule on levels (L286): "h strikes level k iff J^k(y) ≡ ±30⁻¹ (mod h) iff J^(k−1)(y) mod h ∈ Z_h."
- b50. Strikers (L311-315). "stands as stated". "Z_h = ∅ for 107 primes below 3000 ...; for these K_h = 0, and h never strikes a limit column."; MEASURED below 3000: 37 persistent strikers with the listed cycle lengths; "K_7 = 1, K_17 = 2, K_43 = 4, K_109 = 13, K_179 = 15. The maximum, 138, occurs only at 2269."
- b51. N_h ≠ ∅ for every prime h ≥ 7 (L316). PROVED.
- b52. Revealed criterion (L317). "PROVED; it restates ACTING". "For a column x ≥ 15, the next copy is revealed iff no prime 7 ≤ h ≤ x divides a leg."
- b53. Revealed at every level (L287): "for every h ≥ 7, J^(i_h)(y) mod h ∈ N_h, with i_h = min{i : J^i(y) ≥ h}."
- b54. Orbit chain (L288-290, L329). LOCATED. "p_(k+1) + 2 ... ≤ ((p_k + 1)/30)² + 30 < p_k²/4 < p_k#. The last step uses Bertrand."; "It holds for every orbit, revealed or not (0 violations over 17,877 level pairs)."
- b55. Depth measurements (L318-325). MEASURED. Below 10⁷: "delta counts 1: 977777, 2: 260741, 3: 69527, …, 10: 9, 11: 2"; below 2·15^10: maximum finite delta 22 at 360,329,223,301 only.
- b56. Revealed runs (L326-328). MEASURED over columns 1..10⁶: "runs of revealed levels {0: 262714, 1: 3937, 2: 14}, plus column 1, which is revealed at every level."
- b57. 2C re-check table (L363-370): six scripts; a_anchors.py "0 mismatches against the record"; c1_tower.py next-digit law "1800 tests, 0 failures"; c3_runs.py criterion on x ∈ [15, 40000] "10,662 columns, 0 mismatches".
- b58. Note (L374): "Why P^k is all case 1 for k ≥ 2 ...: for odd y, y² + 11 ≡ 4 (mod 8), so J19(y) is even and never a column."
- b59. Split fact (L347): "Established only: 3 and 5 split completely in every ℚ(J^(−k)(a))."

## Regularities whose mechanism is open

- c1. L190: "m_r > r at r = 7..61"; "tail(r) ≠ ∅ at every r = 11..61".
- c2. L202-203: "At every r = 7..61, v(m_r) + 2 > r# and shelf(v(m_r)) > isqrt(r#)." "This clause was labelled PROVED in (4) and is now MEASURED."
- c3. L205-209: "Anc(179) = {7, 11}, the only two-anchor pair in r = 7..61. r = max Anc(m_r) at r = 11..61; r = 7 is the only non-top anchor. Anc(m_r) = {r} at r = 13..61."
- c4. L210: log ratios ln m_r / ln r# "≥ 0.99996 at r ≥ 41. These are height measurements that no proof uses."
- c5. L219: "Deleting all 31918 such copies leaves a witness for every q = 7..23."
- c6. L222: "S_1 from the 14 gears ≤ 1200 ... meets (r, r# − 2] at every prime r ∈ [7, 2·10⁵]."
- c7. L228: "Among h = 7..43, revealed members exist exactly for h = 7, 11, 13."
- c8. L234: least RANGE₆ witnesses at r = 7..61 all exist: "11, 17, 17, 29, 29, 29, 41, 41, 41, 59, 59, 59, 59, 71, 71."
- c9. L325, L343: "Only 1 and 29 have infinite delta."; "W is empty below 2·15^10 (about 1.15·10¹²)."
- c10. L326, L345: column 1 "is revealed at every level"; "no column ≤ 10⁶ other than 1 has more than 2 consecutive revealed levels"; exactly 14 columns have 2 (L327).
- c11. L328: "In 57269, 225181, 306991 and 758441 the second revealed step is a case-19 step."
- c12. L320-324: delta maxima: 11 below 10⁷ reached by exactly two columns; 22 below 2·15^10 "at 360,329,223,301 only"; "No column has delta 21, and 7 columns reach 19."
- c13. L305: mixed fixed points: "Exact deltas 4, 8, 4, 8, each followed by an exit. They do not approximate the 2-cycle."
- c14. L314-315: 37 persistent strikers below 3000 with the listed struck-cycle lengths; K_h maximum "138, occurs only at 2269".
- c15. L313: Z_h = ∅ for exactly 107 primes below 3000 (the list starts 19, 41, 61, 73, 83, 89, 97, 103, 139, 173).
- c16. L194-201: struck primes strictly between the anchors at r = 47..61 are 39, 799, 923, 848; intermediate-gear totals for r = 7..61 "15, 15, 15, 30, 35, 173, 49, 118, 329, 672, 92, 39, 799, 923, 848" ("check sizes, not results").
- c17. L330-332: service intervals of the 2-run columns 7229, 9371, 12421 "overlap" ([23, …), [37 or 41, …)).

## Construction arguments

- g1. Composite leg has a small factor (L59): "a prime h > g has h ≥ g + 2, so h² > g² + 30 ≥ L (by larger_gear_sq). Nat.minFac_sq_le_self gives h² ≤ L, a contradiction." Completed in the kernel (L35). The earlier step "g² + 30 < (g+1)²"
- g2. Missed-copy reveal rule (L167): "The legs are ≤ h² + 30 < (h+2)², h divides neither leg, and 2, 3 and 5 are excluded by the offsets." Completed (kernel b3).
- g3. Pair form reason (L163): "The reason: max Anc(m) = prevprime(σ(m⁺ + 2)), and m is prime."
- g4. Anchor straddle (L154, L172): "the anchor pair straddles the whole of (r, r# − 2]"; "(g_r⁺)² + B = m_r⁺ + 2 > r# at every r, failing or not."
- g5. Copies between the anchors (L176): "Every revealed copy strictly between m_r and m_r⁺ sits at position ≥ 2 on a shelf h with g_r ≤ h < g_r⁺. The case-1 head of g_r⁺ lies between them and is never revealed."
- g6. Service containment (L179): "each of them has service [σ(p+2), p) ⊆ [r⁺, m_r⁺) = service(m_r⁺), so RANGE (coverage) neither needs them nor excludes them." This is where the attempt to draw m_r > r from the copies above r# − 2 ends.
- g7. Transport (L183-185): "A revealed class member p > h has no prime f < h dividing p or p + 2. So no such f divides a leg of c_h, and those legs (< (h+2)², not divisible by h) are prime."; "A class whose c_h is not revealed carries the striker on the same leg in every member, so it holds no revealed copy."
- g8. Fixed row (L186): "the (f−1)/2 nonzero squares must lie in {−a, −a−2}, which forces f ≤ 5." With L157: "This never applies in base 30."
- g9. Base-6 row 5 (L156, L239): "5 divides (g² + 4)(g² + 6) for every g ≥ 7"; "g² ≡ ±1 mod 5 puts a leg of c_g in row 5". Consequence S_1⁽⁶⁾ = {29}.
- g11. RANGE ⇒ RANGE₆ (L241): "since every base-30 copy is a base-6 twin pair in the same interval."
- g12. Chain ⇒ range (L100-102): "The proof takes k = Nat.find (∃ k, q < p k) ... If k = 0: 31 ≤ 210 = primorial 7 ≤ primorial q. If k = j+1: p j ≤ q, so p(j+1) + 2 ≤ primorial(p j) ≤ primorial q." Completed (kernel); the chain itself is a hypothesis (C).
- g13. Orbit chain (L289): "p_(k+1) + 2 = x_k² + 30 or x_k² + 12, which is ≤ ((p_k + 1)/30)² + 30 < p_k²/4 < p_k#. The last step uses Bertrand." Exact stop: L352 "Under the hypothesis that the orbit is revealed"; L345 whether any column of W is revealed at every level is open.
- g14. Periodicity (L295): "(y + 2·15^m t)² ≡ y² (mod 4·15^m), so y mod 2·15^m determines J(y) mod 2·15^(m−1)."
- g15. Case-1 only from level 2 (L374): "for odd y, y² + 11 ≡ 4 (mod 8), so J19(y) is even and never a column."
- g16. Real periodic points (L306): "J(y) − y = (y − 1)(y − 29)/30, J(ℝ) ⊆ [29/30, ∞), and J is increasing there."
- g17. 2-adic cycles (L308): "an isometric permutation lifts each cycle mod 2^n to a cycle of equal or double length. So exact periods in Z_2 are powers of 2." Stop: L346 "Only periods ≤ 4 are certified."
- g18. N_h ≠ ∅ (L316): "1 is struck iff h ∈ {29, 31} (copy 1 = (29, 31)). 29 is struck iff h ∈ {11, 13, 67, 79} ... The two sets are disjoint."
- g19. Revealed criterion (L317): "This is exact because √(x² + 30) < x + 1 iff x ≥ 15."
- g20. Empty Z_h (L313): "for these K_h = 0, and h never strikes a limit column."
- g21. No congruence decides W (L344): "since every cylinder of every length holds integers."; L345: "no finite striker set forbids it."
- g22. Tail-shelf bound (L257): "holds by definition from each copy's own height; it is not an existence bound."
---

## The owner's words

No sentence in this file is attributed to the owner. The file refers to "the brief" and "the spec" (the round's instructions) in these places; the wording of the brief is not quoted:

## Open leads

- f3. L248: anchors stop at r = 61.
- f4. L249: "'Every r ≥ 13 is the only anchor' is open past r = 61."
- f5. L250: "Tails were enumerated exhaustively only at r ≤ 23. At r = 29..61 only the least tail copy, the greatest tail copy and v(m_r) were located."
- f6. L251: "the intermediate-gear list was not independently re-derived."
- f7. L174: the "S_1 finite" failure mode "has to be treated on its own."
- f8. L171: "Nothing makes the failing r the top anchor."
- f9. L254: "No proof step bounds the height of a revealed copy."
- f11. L342-344: "Whether W is empty, that is, whether L ∩ ℕ is exactly {1, 29} or is infinite."
- f12. L345: "Whether any column of W is revealed at every level. Such a column would give RANGE at every q ≥ σ(30J(y) + 1), and no finite striker set forbids it."
- f13. L346: "2-adic periodic points of period ≥ 8. Only periods ≤ 4 are certified."
- f14. L347: "Class counts at levels ≥ 4, the Galois group of the J-tower, and the Frobenius at h, which governs |E^(k)_h|."
- f15. L348: rational non-integer points of L "were not examined."
- f16. L349: "Numerical coverage: the striker checks cover primes up to 3000, and the raw leg checks cover h < 400 and levels ≤ 4."
- f17. L375: "Not re-run here: the Lean builds (per the brief); the dynatomic factorisations; K_h and the persistence lists; the 525-case transport grid (a lighter scan was run instead); the cycle data at 2²⁰."
- f18. L19: the three modules "are untracked (git status `??`)" and "none is in defaultTargets".
- f19. L435: "the fix report was cut off after item 20, so this assembly checked them on disk."
- f21. L381: the map is "untracked (not committed)".
