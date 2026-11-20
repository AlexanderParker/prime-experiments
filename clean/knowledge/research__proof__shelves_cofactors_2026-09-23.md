# research/proof/shelves_cofactors_2026-09-23.md

## Objects

1. Copy `j` with legs `(30j−1, 30j+1)`: used throughout, not defined in one place; seen at L8 ("g² ≤ 30j+1"), L80 ("Copy 1 = (29, 31)"), L171 ("(30j−1)(30j+1)").
2. Acting (A1, L8): "Gear g acts on copy j iff g² ≤ 30j+1. Writing the struck leg as g·h, this is exactly h ≥ g."
3. Revealed copy (L80, L153): "Gear 5 acts there but strikes nothing, so copy 1 is revealed"; "revealed ⇔ both legs prime".
4. Shadowed strike (A3, L12): "Every strike that does not act is shadowed. The least prime factor of that leg acts on the same copy."
5. Below-square strike (A4, L14): a strike of gear g below its own square.
6. The missed copy `c_g` (B1, L24, L27): "the lowest copy at or above height g² that g does not strike"; "c_g is copy J_g = ⌈(g²+1)/30⌉". Case 1 / case 19 by `g² mod 30` (L25-26, L264).
7. Inert gear (B5, L37): "A gear h is inert when it can never strike c_g for any prime g > h of the given case."
8. Excluded classes `E_h` and local factor `w_h` (B8 L48; L274): "w_h = 1 − |E_h|/(h−1)".
9. `t_g`, `x_g` (B9, L50-52): "t_g = 15⁻¹ mod g"; `x_g ≡ −1` (case 1), `x_g ≡ −2·5⁻¹` (case 19).
10. `p1`, `p2`, the n-th missed copy (B10 L56; L281 "p1, the length of the silent run headed by c_g"; L295).
11. Protection from above (B11, L62): "No gear larger than g acts on J+M".
12. Shelf (C1, L75-77): "shelf(g) = [j_g, j_g'), where j_g = ⌈(g²−1)/30⌉ = ⌊(g²+11)/30⌋ = (g²−1+12χ(g))/30, with χ(g) = [g² ≡ 19 mod 30]."
13. Shelf size `N(g)` and gap `G = g'−g` (C2, L83).
14. Own-shelf silence and `off(r)` (C4, L89; table L305): "g strikes no copy of its own shelf".
15. Deferral (C8, L113): "For a silent gear, the first acting strike lands on the shelf of the largest prime in (g, g + off/2 − 1]."
16. `R_i`, `S_i`, `V(p)` (C11, L121): "R_i = S_i ∩ V(p_i), where V(p) is the survivor set of machine p."
17. `M_i` (C13, L125): "the least machine that reveals shelf i".
18. Cofactors (D1-D3, L128-135): "Strikes of gear g are in bijection with cofactors h ≡ ±u mod 30, where u = g⁻¹ mod 30"; "k0 = min(u, 30−u) ∈ {1, 7, 11, 13}"; "j0 = (g·k0 − ε)/30"; "a_g = −ε·j0 mod g".
20. `T` (D6, L152): "a composite has a prime factor at or below its square root".
21. Variant machines M210, M2310, SKEW (D6, L154-159).
22. Survivor classes `S_q` (E1, L162): "S_q = ∏_{7≤g≤q} (Z/g ∖ {±a_g}) mod M_q = q#/30. Equivalently S_q = {j : gcd(900j²−1, M_q) = 1}".
23. Affine stabiliser of `S_q` (E2, L165).
24. `P(j)` (E3, L171): "the least prime factor of (30j−1)(30j+1)".
25. Thresholds `A_up`, `A_lo` and the blind count `blind_x` (E4-E5, L174-179).
26. Gear pair `p < q = p + d`, same-leg and split joint copies, `w` (F1, L188-191); least split copy and `c` "defined by d·h_p = c·q ± 2" (F3, L195).
27. First-strike copy (F5, L201): "J_g = min{j ≥ 1 : g | 30j ± 1} = min(a_g, g − a_g)". (The symbol `J_g` is also used at L27 for `⌈(g²+1)/30⌉`.)
28. Twin classes A, B, C and Type-C twins, `j* = (p+1)/30` (F7 L215-217; L338-340).
29. Total blame map (L233): "b(j) = lpf(30j−1)".

## Laws, each with its status

Statuses are as written: "Re-checked" ranges are the assembler's own re-runs (L3).
1. A1 (L8): acting iff `h ≥ g`. "It is a per-integer identity."
2. A2 (L10): "For j ≥ 1: no acting gear strikes j iff both legs are prime." Proof given. "Copy 0 is the single exception".
3. A3 (L12): every non-acting strike is shadowed.
4. A4 (L14-21): "Gears 7 and 11 are the only gears with no strike below their own square. The number of below-square strikes of gear g is exactly 2⌊g/30⌋ + c(r)". Re-checked: all gears ≤ 2000, raw; 1043 below-square strikes (gears < 500, copies < 3000).
5. B1 (L24-29): location and legs of `c_g`. "Re-checked: all gears < 50000, both readings, raw."
6. B2 (L31): g divides neither leg of `c_g`. Argued.
7. B3 (L33): "No gear larger than g acts on c_g." Argued.
8. B4 (L35): "A gear h with 7 ≤ h < g strikes c_g iff g² ≡ −A or −B (mod h)"; "each h excludes 0, 2 or 4 classes of g mod h."
9. B5 (L37-40): inert-gear classification by `h mod 7`, `mod 120` (case 1), `mod 3`, `mod 40` (case 19). "Re-checked: residue form for all h ≤ 5000; raw with prime g < 10⁵ for the first 60 gears."
10. B6 (L42): "Gear 7 never strikes c_g in case 1. In case 19 it strikes c_g iff g ≡ ±2, ±3 mod 7. Re-checked for g < 200000."
11. B7 (L44-46): "c_g survives every smaller gear iff both legs of c_g are prime." Gears 7..199999: 233 case-1 gears and 95 case-19 gears; "The congruence count and the both-legs-prime count agree. Re-checked."
12. B8 (L48): "Only for each fixed finite H: ... relative density ∏ w_h ... This follows from CRT and Dirichlet."
13. B9 (L50-54): "g strikes copy J+M iff M ≡ x_g or x_g + t_g (mod g)"; "exactly g−2 of every g consecutive copies above the square are missed. Re-checked for gears < 30000; raw for gears < 3000."
14. B10 (L56-60): "p1 = 1, 2, 1 at g = 7, 11, 29, and p1 ≥ 3 for every other gear ... Proof: p1 ≤ 2 forces g ≤ 45. Re-checked for gears < 30000."
15. B11 (L62): "No gear larger than g acts on J+M iff M < (g'² − g² − B)/30, with B = 30 in case 1 and B = 12 in case 19. Re-checked for case 19, g < 20000."
16. B12 (L64-72): n-th missed copy, congruence count against both-legs-prime count, gears 7..199999: n=1 233/95 vs 233/95; n=2 513/157 vs 513/157; n=3 167/327 vs 167/326. "The single n=3 mismatch is at g = 17, with legs (359, 361) and 361 = 19²."
17. C1 (L75-81): shelves "tile the copies from j = 2 onward"; "Re-checked for gears < 2·10⁶."
18. C2 (L83-85): "N(g) = (G(2g+G) + 12(χ(g')−χ(g)))/30"; "the only shelves of size ≤ 2 are those of 7, 11 and 17, each of size 2" (gears whose next gear is ≤ 2·10⁶).
19. C3 (L87): "The acting set on every copy of shelf(g) is exactly the primes in [7, g]. Re-checked raw on copies 0..19999."
20. C4 (L89-101): own-shelf silence iff `g(g+off(r)) ≥ g'²`; classification by r (never silent for r = 1, 7, 11, 19, 29; r = 17 iff g+2 prime; r = 13 iff g+4 prime; r = 23 iff g+6 or g+8 prime). "It is a theorem." "Re-checked for gears ≤ 300000; below 30000 there are 3242 gears, 576 of them silent."
21. C5 (L103): "c_g = j_g in case 19 and c_g = j_g + 1 in case 1. c_g lies in shelf(g), and g strikes every copy from j_g up to c_g."
22. C6 (L105): "If g is silent, every composite leg on its shelf has least prime factor < g."
23. C7 (L107-111): own-shelf strike count for twins at the gear: 1 (r = 11), 2 (r = 29), 0 (r = 17). "Re-checked for gears ≤ 300000."
24. C8 (L113-115): deferral law, with argument; "Re-checked for gears ≤ 300000."
25. C9 (L117): step law, "isqrt(H) = g + δ/2 − 1 whenever (δ/2−1)² − e ≤ 2g and δ²/4 > e."
26. C10 (L119): "Runs of consecutive silent gears have length at most 2 ... 282 such runs below 300000 (re-checked)."
27. C11 (L121): "Every acting strike on shelf(p_i) comes from a gear ≤ p_i. So R_i = S_i ∩ V(p_i)".
28. C12 (L123): "No shelf contains a mirror pair (j, P−j) with P = p_i#/30, since every shelf element is below P/2."
29. C13 (L125): `M_i` equals "the maximum, over the shelf's copies with a composite leg, of the least prime factor among those composite legs."
30. D1 (L128): strikes in bijection with cofactors `h ≡ ±u mod 30`.
31. D2 (L130-131): admissible cofactors `≡ ±k0 mod 30`; "(Z/30)*/{±1} is cyclic of order 4, generated by [7]"; over the first 2000 gears k0 = 1, 7, 11, 13 occur 488, 507, 497, 508 times (re-checked).
32. D3 (L133-137): struck copies `j = m·g ± j0`; "The gaps alternate g − 2j0 and 2j0"; "The first acting cofactor is g + off(r)". "Re-checked raw for gears ≤ 2000."
33. D4 (L139-140): first acting cofactor on each leg; "re-checked on the first 3000 gears"; "h_lo ≠ g in every row. This alone does not show that c_g is missed; that is proved by B1–B3."
34. D5 (L142-150): "15·t_g = k·g + 1" with k = 14, 2, 4, 8, 7, 11, 13, 1 by class; "15σ_g = k'g ± 1, with k' ∈ {1, 2, 4, 7}"; "(p−1)/15 ≤ σ_p ≤ (7p+1)/15". "Re-checked for gears ≤ 30000."
36. E1 (L162-163): `|S_q| = ∏(g−2)`; "For q = 7, 11, 13, 17: 5, 45, 495, 7425 (re-checked)."
37. E2 (L165-168): "The affine stabiliser of S_q is exactly {j ↦ uj : u² ≡ 1 mod M_q} ≅ (Z/2)^r. Translations are excluded."; "∏(g−3) survivors lie in free orbits."
38. E3 (L170-172): "the reduction S_{q'} → S_q is onto and exactly (p−2)-to-1"; "For j ≥ 1, j ∈ S_q iff q < P(j)"; "The integer intersection of the whole tower is {0}."
39. E4 (L174): `A_up = ⌈(g²−1)/30⌉`, `A_lo = ⌈(g²+1)/30⌉`; equal iff `g² ≡ 19 mod 30`.
40. E5 (L176-179): "Each gear g > q strikes exactly two of the g subclasses mod M_q·g of each class, one per leg. It removes nothing below A_up."; blind count "takes at most two consecutive values."
41. E6 (L181-182): "Gears above q delete no class; they only refine. Among copies j ≥ 0 of S_q, those acted on by no gear above q are exactly {0} and the copies with both legs prime."
42. The latest first revealed copy is in class 548, at copy 35583 (re-checked)."
43. E8 (L186): "Machine-gears-only theorem: some copy of the range is struck by no gear ≤ q."
44. F1 (L189-191): "Both strike copy j ⇔ (30j)² ≡ 1 mod pq"; four classes; "For twins, w = p+1 exactly."
45. F2 (L193): "Per period pq: 4 copies struck by both, 2(q−2) by p only, 2(p−2) by q only, (p−2)(q−2) by neither (CRT)."
46. F3 (L195-197): "both gears act iff c > d; c is constant on each class of p mod 15d (the table in 3.E was re-checked for p < 6000)."
47. F4 (L199): "Twins occur only for p ≡ 11, 17, 29 mod 30." Formulas "re-checked for all twin pairs with p < 200000".
48. F5 (L201-207): first-strike separation `J_q − J_p` formulas "hold with 0 mismatches over: 2158 twin pairs, 2135 cousin pairs (including (7, 11)), 4294 sexy pairs, all with p in 7..199999, using exact rational comparison." "The brief listed this as UNRESOLVED; this assembly settled it."
49. F6 (L209-213): sexy pairs, two constructions (p ≡ 11 mod 90; p ≡ 73 mod 90); "Neither gear acts for p > 11 in (i) or for p ≡ 73 mod 90 in (ii)." "Re-checked: 32 pairs with p < 6000."
50. F7 (L215-219): "Type-C twins (p ≡ 29 mod 30) have exactly two joint copies below about q² that are not acted on by both gears"; "Twins at 11 or 17 mod 30, and all cousins, have neither kind."
51. F8 (L221-225): "p strikes c_q iff p | d²+10 or d²+12 (q² ≡ 19 mod 30), or p | d²+28 or d²+30 (q² ≡ 1 mod 30)." For d ≤ 20, d < p, p ≤ 20000: p strikes c_q exactly for (13,17), (17,19), (23,31), (29,41), (67,83); q strikes c_p exactly for (17,23), (19,23), (31,43), (41,59), (83,103); "among twins, (17,19) is the only pair with a hit."
53. 3.A reachability of each leg (L269-273): "(−28/h) = (h/7)", "(−12/h) = (−3/h)", `(−10/h) = 1` iff h mod 40 in the listed set, `(−30/h) = 1` iff h mod 120 in the listed set.
54. 3.A local factors (L274-279): "Products up to h < 200000 (numerical): 0.026292 (case 1) and 0.010835 (case 19). Summed predictions: 298.94 and 125.08, against raw survivors 233 and 95. Inert gears: 4514/17981 (case 1) and 4474/17981 (case 19)."
55. 3.A `p1` table and `p2` (L281-295); "Gear 7's reach is periodic in n with period 7" (L295).
56. 3.B cofactor ordering table and formulas (L299-313).
57. 3.C offset tables and separation `(k', sign)` (L316-324).
58. 3.D shelf decomposition: size by class (L327-332), e.g. "(17,2) → (2g−4)/15".
59. 3.E twin, cousin, sexy formulas and least-c tables (L337-354): e.g. "J_q − J_p: (7−2p)/15 (A), (2p+11)/15 (B), 0 (C)"; "Cousins never have c ≤ 4."

## Regularities whose mechanism is open

1. Least-c constancy (L197, L361): "c is constant on each class of p mod 15d"; "Why the least-c table is constant on p mod 15d. The argument gives only p mod 30d."
2. Raw survivors against the product prediction (L278, L358): "Summed predictions: 298.94 and 125.08, against raw survivors 233 and 95"; "The raw/product ratios at 200000 are 1.283 and 1.317."
3. Sexy pairs (L362): "each pair in classes 11 and 73 mod 90 has exactly one split copy and the other classes have none. This is measured only for p < 6000."
4. E7 (L184): all 495 classes of machine 13 hold a revealed copy below 10⁶;
5. Shelves of size ≤ 2 are only those of 7, 11, 17 on the checked range (L84). No argument given beyond the size formula.
6. k0 occurrence counts 488, 507, 497, 508 over the first 2000 gears (L131). mechanism: open.
7. Inert-gear counts 4514/17981 (case 1) and 4474/17981 (case 19) (L279). mechanism: open for the near-equal counts.
8. B12 counts (L66-70): case 1 / case 19 = 233/95 at n=1, 513/157 at n=2, 167/327 at n=3. mechanism: open for the change with n beyond "Gear 7's reach is periodic in n with period 7" (L295).
9. Silent gears: 576 of 3242 below 30000 (L101). Count reported without mechanism.
10. M210: "gear 11 deviates, to 298" (L158). mechanism: open.
11. SKEW (L364): "its raw least-cofactor set has an extra value 19 from the j ≥ 1 boundary, not traced gear by gear."
12. F8 lists as printed (L222-223): the larger gear of each "p strikes c_q" pair is the smaller gear of the corresponding "q strikes c_p" pair (17, 19, 31, 41, 83). The document does not remark on this.

## Construction arguments

1. A1 (L8): "Writing the struck leg as g·h, this is exactly h ≥ g." Complete as stated.
2. A2 (L10): "the least prime factor p of a composite leg has p² ≤ leg, so p acts." Complete; exception "Copy 0".
3. A3 (L12): "The least prime factor of that leg acts on the same copy." Complete.
4. B1 (L28): "In case 1 the upper-leg reading first reaches (g²−2, g²), which g strikes because it contains g². This step is needed in the proof." Complete.
5. B2 (L31): "Otherwise g would divide 10 or 12 (case 19), or 28 or 30 (case 1). The only prime ≥ 7 dividing any of these is 7, which divides 28, and gear 7 is a case-19 gear." Complete.
6. B3 (L33): "The next gear satisfies g'² ≥ (g+2)² > g²+30." Complete.
7. B4 to B7 to B8 (L35, L44, L48): c_g survives every smaller gear iff both legs prime; each h excludes 0, 2 or 4 classes.
8. B9 (L54): "So exactly g−2 of every g consecutive copies above the square are missed." Complete.
9. B10 (L59): "Proof: p1 ≤ 2 forces g ≤ 45." Complete.
10. C4 (L99): "It is a theorem. The lower-leg edge case g(g+off)+2 = g'² is proved impossible: it forces g ∈ {7, 17, 31}, and none of those has a matching gap." Complete.
12. C11 (L121): "Every acting strike on shelf(p_i) comes from a gear ≤ p_i. So R_i = S_i ∩ V(p_i)".
13. C12 (L123): "No shelf contains a mirror pair (j, P−j) ... since every shelf element is below P/2." The weaker form
14. Silence does not propagate (L243): "g = 17 is silent; gear 19 strikes leg 361 at copy 12 = j_19, on its own shelf."
15. D6 (L152-159): what follows from `T` alone and what does not.
16. E3 and E6 (L170-172, L181): "The integer intersection of the whole tower is {0}."; "Gears above q delete no class; they only refine." Stopped there.
17. E5 (L176-178): "Each gear g > q strikes exactly two of the g subclasses mod M_q·g of each class, one per leg. It removes nothing below A_up." Stopped there.
18. E8 (L186): "Machine-gears-only theorem: some copy of the range is struck by no gear ≤ q." Stated without the argument.
19. F1-F2 (L189-193): "Both strike copy j ⇔ (30j)² ≡ 1 mod pq"; per period "4 copies struck by both ... (CRT)". Complete.
20. F8 (L221): "p strikes c_q iff p | d²+10 or d²+12 ... or p | d²+28 or d²+30". Complete.

## The owner's words

none attributed to the human. Three references to "the brief":

## Open leads

Section 4, "What was open" (L356-366), ten items, none picked up later in the document:
1. L357: "Whether infinitely many gears g have c_g revealed. Equivalently, whether g²+28, g²+30 (resp. g²+10, g²+12) are simultaneously prime for infinitely many prime g."
2. L358: "Whether survivors of the full sieve over all h < g have density equal to ∏_{h<g} w_h. Only the fixed-H statement is proved."
3. L359: "Closed forms, in terms of L-values, for the two singular-series constants."
4. L360: "Survivor censuses of the n-th missed copy for n ≥ 4. The classification is stated for general n but checked only for n ≤ 3."
5. L361: "Why the least-c table is constant on p mod 15d ... There is also no general-d rule for which classes give c ≤ d."
6. L362: "A proof that, for sexy pairs, each pair in classes 11 and 73 mod 90 has exactly one split copy and the other classes have none."
7. L363: "An M210 crossover law and silence criterion. That they differ from the real machine is argued, not measured."
8. L364: "The SKEW boundary effect ... not traced gear by gear."
9. L365: "Enumerated-class checks of the shelf–survivor identity beyond machine 23. Only the equivalent predicate form was checked beyond it."
10. L366: "Which acting-based statement forbids a total blame assignment.
11. L371: the exhaustive affine-stabiliser search "was run only up to M = 1001".
12. L373-380: raw strike enumeration to gear 2000 ("gears 2000–9000 have only windowed spot checks"); raw crossover check to gear 5000; raw joint-class scans to p ≤ 260; least-c search to p < 6000; acting-escape scan to p < 20000; revealed copies to j ≤ 300000; cut and class-coverage sweeps to 10⁶ copies.
13. B11 "Re-checked for case 19, g < 20000" (L62); no case-1 re-check range is stated.
14. B5 raw check "for the first 60 gears" only (L40).
