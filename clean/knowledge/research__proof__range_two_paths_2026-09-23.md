# research/proof/range_two_paths_2026-09-23.md

## Objects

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

## Laws, each with its status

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
- b14. A1.14 R14′ (L173-185): (ii) "The target holds for all q iff the revealed gears 7 = g_0 < g_1 < … form an infinite sequence with g_{i+1}² + B ≤ (g_i² + A)# for every i."; "(iii) The target implies the range statement and infinitely many revealed c_g." Measured (i): "It holds at every prime q ∈ [7, 39377242978] through the 328 revealed gears below 200000 (233 in case 1, 95 in case 19)."; "All 327 hand-offs below 200000 hold". Status [R]. Path A, A2 inert:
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
- b50. B1.9 "(13) Orbit measurement, open" (L543-546): "For q = 7..67, every window offset-2/3 exposure has a revealed stabiliser-orbit copy in the range." Status [C], measured, 0 exceptions. Path B, B2 rungs:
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
- b62. B2.12 (L640-642): y = 13, shelf 17: "The centres are 312 and 348. Their nearest known-opening translates are 150150 and 30030, both at or above 19² = 361." Status [C]. Path B, B3 stabiliser:
- b63. B3.1 (L646-648): "They are exactly c = 0, U² ≡ 1 mod q#/6, with U ≡ ±1 mod 5. No shift by r·(q#/30), r = 1..4, preserves S." Status "[R] q = 7..17: 4, 8, 16, 32 maps."
- b64. B3.2 survivor classes (L650-652): "Class 0 is a survivor but has no copy in the range. Each of the ∏(g−2) − 1 nonzero survivor classes has exactly one copy in the range." Status "[R] q = 7..19."
- b65. B3.3 orbits and B3.4 ties (L654-661): "uj ≡ j iff D_u | j."; "Tied gears (g | j'² − j²) have equal status on j and j'. Untied gears strike at most one of them." Status [C].
- b66. B3.5 fixed copies (L663-669): "u ≠ ±1 fixes exactly M/D_u − 1 copies."; "For u ≠ ±1: √(M+1) ≤ u ≤ M − √(M+1)." Status "[R] Fixed sets. [C] Bounds."
- b69. B3.8 (L680-687): "A pair is forced iff every gear in (q, sh(j')] divides t."; "A forced pair never goes upward." Status [R].
- b70. B3.9 repaired (9) (L689-696): (a)-(d); "Forced ties from columns: exactly 2→1, 3→1, 3→2, 8→3, 13→3, 13→4, 3→5, 32→9."; "Bounds: G(j') ≥ 25j'² for j' ≥ 10, and G(j') > j'² for j' ≥ 4." Status "[R] j' ≤ 3000."
- b71. B3.10 (L698-699): "Only q = 7, u = 6." Status [C].

## Regularities whose mechanism is open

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
- c13. (L509, L826) "Measured, open: for all 187,237 exposures with 4 ≤ j < 2·10⁶ (25,343 with j < 200000), neither source leg strikes r."
- c14. (L535, L879) Downward-transfer targets: "Pairs per target copy: {1: 102173, 2: 40822, 5: 9021, 6: 1693, 8: 1657, 9: 1671, 14: 17, 19: 2, 20: 3, 27: 3}"; "the targets reach at most copy 27".
- c15. (L544, L823) "For q = 7..67, every window offset-2/3 exposure has a revealed stabiliser-orbit copy in the range."; "No proof; measured to q = 67."
- c16. (L599-605, L828) Mean cost near a quarter of X# (y = 13: "[0.2495, 0.2508]"); "Mean cost ≈ X#/4. Open."
- c17. (L829) "A closed bound on k*. None; the measured maximum is 9."
- c18. (L631, L782) Translation fits "exactly ... all at y = 5"; "a fit at y ≥ 7. There is none".
- c19. (L672, L834) "p⁴ < 30q# ... agrees with the direct test at every prime q in [7, 20000]"; "Necessity of p⁴ < 30q# in B3.6 is open."
- c20. (L682-685, L833) Above-window forced pairs at q = 7..23: "0, 1, 3, 3, 17, 18"; "no structural rule for when the gears in (q, sh(j')] divide t (measured only for q ≤ 23)".
- c21. (L699) "Invariant revealed sets. Only q = 7, u = 6."

## Construction arguments

- g1. Escape classes survive every finite row set (L95-96, L130-131). Argument: "Passing row h refines each class (h − 1 − e_h)-to-1. No class is lost."; "Each is a unit class, so by Dirichlet it holds infinitely many gears. Every row of H acts on each such gear g > max H, and none of them strikes it."
- g2. Dormancy of a row just above itself (L119-121). Argument: "Row h is silent on every g with |g − kh| < √(h − B) ... In particular it is silent on the open band (h, h + √(2h − B'))."; "For h to strike c_{h'} (h' the next gear) needs (h' − h)² ≥ 2h − B'."
- g3. Cover with no cutoff against cover with the cutoff (L149-152). Argument: "With all primes ≥ 7 as rows and no cutoff, every c_g is covered. The blame is b(g) = lpf(g² + A_g)"; "Rows 7..isqrt(q#) with no cutoff leave uncovered exactly {g ∈ T_q : both legs prime}."; "on L_q a non-cover rests on the cutoff."
- g4. Inert gears (L250, L246). Argument: "No gear is inert at every copy, and ell + 1 ≤ h."; "All four states occur for every h ≥ 7."
- g5. Protected region (L341, L348). Argument: "The eligible gears on every copy of the region are exactly the primes in [7, g]."; "A copy of the region is revealed iff both legs are prime."
- g6. Single-gear covers (L367-368). Argument: "h strikes two copies D apart iff h | D or h | 15D ± 1. So consecutive copies force h = 7, and copies two apart force h ∈ {29, 31}. No single gear covers a stretch with l ≥ 3."
- g7. Silent gear on its own shelf (L331-332). Argument: "Case 1: g strikes nothing on shelf(g) except the head copy iff d < s."; "Case 19: g strikes nothing on shelf(g) iff d < s, i.e. iff (g, g+s−1] holds a prime."
- g8. Distance law for neighbour kills (L405, L414-415, L423, L428-429). Argument: "g² + A' = h(h + 2d) + (d² + A'), so kappa = (d² + A')/h"; kappa floors; "Hence d² ≥ 2h − 30."; "The previous gear kills c_next iff the prime gap lies in E(p)."
- g9. R8, a missed copy untouched by its r nearest lower gears (L455-463). Argument: blocks of length √(2x − 30) against the number of gears in (x, 2x].
- g10. Translation law (L489, L501-506). Argument: "g strikes column 5j + e iff g strikes copy c(j, e)"; at r "the exposure removes at most one of the two strike classes"; "L1 never strikes the lower leg of r"; "Along r + kM, each such g strikes exactly 2 of every g consecutive copies, one per leg."
- g11. Class copies in the range (L518-520). Argument: "The count is ≥ 1 on every window lap. Above the window it is 0."
- g12. Exact downward transfer (L533). Argument: a copy j′ below an exposed column with (5j′)² ≡ n² mod M(j′) "is revealed".
- g13. The stabiliser has no translation (L553, L647). Argument: "The affine stabiliser is exactly {n → un : u ≡ ±1 mod every p in [5, y]}, with no translation."; "No shift by r·(q#/30), r = 1..4, preserves S."
- g14. Transfer cost floor (L569-570, L595, L610-613). Argument: "every translate spans at least ⌊6k*M/y#⌋ laps"; "Every cost is at most X#/2 − 3M."
- g15. Ties and forced pairs (L659, L676, L681, L686). Argument: "Tied gears (g | j'² − j²) have equal status on j and j'. Untied gears strike at most one of them."; "For a forced pair, REV(j) ⇒ REV(j')."; "A forced pair never goes upward."
- g17. Acting sets within a lap (L619-621). Argument: "A lap splits into exactly 1 + #{primes g > y : Yj + 1 < g² ≤ Yj + y#} acting sets. This is proved for j ≥ 1 at 5 ≤ y ≤ 29."

## The owner's words

The document is written in the first person by the assembling agent (L4, L7, L850). No sentence is attributed to the human by name. Statements quoted from "the brief" and from the angles:

## Open leads

Section 4, "Open (open questions)" (L806-835), each as written:
- f1. (L809) "R14 target. For every q, does some g in F_q have both legs of c_g prime? Equivalently, is the revealed hand-off sequence infinite? No argument yet shows the union of row exclusions leaves a family gear uncovered for every q."
- f2. (L810) "Converse. Does the range statement imply the R14′ target?"
- f3. (L811) "Is ell_c(h) bounded? Only the O(√h) least-non-residue bound is proved; the maxima 8 and 13 are measurements."
- f4. (L812) "Density law 2^(−r_L). It rests on Dirichlet. It was checked only for h ≤ 200000 and L ≤ 13 ... Ranks and free copies are computed only for L ≤ 60."
- f5. (L813) "Gears above g acting on copies beyond the protected stretch are not analysed; the threat set covers h < g only."
- f7. (L815) "Later g-silent runs inside the protected region when L > p1: lengths not tabulated."
- f8. (L816) "Empty head stretches and regions. Are there finitely many? Measured only to g = 10⁶ (5 stretches, 3 regions)."
- f9. (L817) "Equality families. Is any of F10, F30, F12e, F28e, F12o, F28o infinite?"
- f10. (L818) "Finiteness of the previous-gear and r-th-gear kill lists unconditionally beyond 4·10¹⁸. The 10⁸ → 4·10¹⁸ extension rests on the published maximal-gap table, not re-verified."
- f11. (L819) "R8 for r > 12 when 149 ≤ q < 10¹⁵."
- f12. (L820) "Whether every c_g in a range can be killed by some gear."
- f14. (L824) "S4-type existence for sources near n ≈ q#/6."
- f15. (L825) "Target-modulus transfer from sources above the range into the range."
- f16. (L826) ""No source leg strikes r" is a measurement only (j < 2·10⁶)."
- f17. (L827, L530) "The partner condition in B1.6 was never recomputed."; "The partner condition M(j) ≤ 25(N−1)² − (5j+e)² was carried and never recomputed."
- f18. (L828) "Mean cost ≈ X#/4. Open."
- f19. (L829) "A closed bound on k*. None; the measured maximum is 9."
- f20. (L830) "Upward landings (c' + 1 ≥ nextprime(X)²) were not studied."
- f21. (L831) "The destination-gear version (rungs R3) has no measurement."
- f22. (L832) "(7b) half (ii) for y ≥ 31. It needs either exact G_31 (3.3·10¹⁰ columns) or a non-counting proof of G_y ≤ 4√(y#)."
- f23. (L833) "Stabiliser: no structural rule for when the gears in (q, sh(j')] divide t (measured only for q ≤ 23)."
- f24. (L834) "Necessity of p⁴ < 30q# in B3.6 is open."
- f25. (L835) "The q = 23 tie check on non-machine gears covered only 2 units and gears ≤ 60."
Section 5 and in-text:
- f26. (L842) "Not attempted, beyond budget: exact G_31 by enumerating 3.3·10¹⁰ columns."
- f28. (L848) "Path B translation worker's note: "machines q ≥ 53 not computed". This refers to the S1/S2 counts."
- f29. (L4, L15-22) The scripts are in a session scratchpad folder outside the repo ("C:/Users/Alex/AppData/Local/Temp/claude/.../scratchpad/rec2309/"); [C] items were not re-run (L5).
- f30. (L466) Figure discrepancy left standing: "r_max(10¹⁶) = 2,637,438 in my float recomputation (the angle quotes 2,637,440)."
- f31. (L216) "Six predicted triples are unrealised below 200000; they are realised beyond it (fill6.py)." Carried, not reproduced.
- f32. (L871) "(1) depends on reading "acts" as square-eligible."
