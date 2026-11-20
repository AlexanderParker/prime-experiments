# Lane 35 reader report

## Files and line ranges read

| # | File | Range in list | Read |
|---|------|---------------|------|
| 1 | docs/proof-search/alignment-rules-index.md | lines 1938-2384 | lines 1938-2384, every line |
| 2 | docs/proof-search/alignment-rules.md | lines 1-2220 (whole file) | lines 1-2220, every line |
| 3 | docs/proof-search/anchor-235.md | lines 1-550 (whole file) | lines 1-550, every line |

Every line in the list was read: YES. Nothing in the list was left unread. Nothing outside the list
was opened (apart from the list file itself, research/proof/review_2026-11-14/lists/lane_35.txt).
Read in the order listed, in consecutive chunks with the Read tool.

Item counts per letter (document 1 / document 2 / document 3 / total):
a objects 36 / 72 / 33 / 141; b laws 52 / 129 / 50 / 231; c regularities 22 / 77 / 27 / 126;
d owner's words 0 / 1 / 7 / 8; e closings 34 / 217 / 33 / 284; f loose ends 21 / 91 / 18 / 130;
g construction arguments 27 / 113 / 26 / 166.

Conventions used below: "L1938" means source line 1938 of the document being reported. Quotes are
verbatim from the document. Items are numbered per letter per document so they can be counted.

---

## Document 1: docs/proof-search/alignment-rules-index.md, lines 1938-2384

The range covers three index sections: "J. The tooth-counterfactual family" (L1938-2023),
"K. Certificates: LP duals, CSP, potentials, convexity" (L2025-2156), "L. The covering / hazard line,
and the early-route objects" (L2158-2384). Every entry has the fields Statement / Calculates / Status
/ Where / Limits. The range starts and ends mid-file; symbols used but not defined inside the range:
`Q*_J`, `L` (the J4/J6 quantity), `F_2`, `F_3`, `T2/T3`, `R89/R90`, `H1`, `U18`, `Wall V`, `FS_max`,
`W_inc`, `s_min`, `[S]`, `[La]`, `[Ar]`.

### a. OBJECTS

1. Tooth-counterfactual family `V(y)` (L1940-1943): "keep the gears and the mirror symmetry (teeth `+-v_q`), let `v_q` range over `{1..(q-1)/2}`; every member has the same period, the same `prod(q-2)` openings and the same per-gear density -- only positions move." Sizes "`|V(y)| = 30 / 180 / 1440 / 12960` at m11/13/17/19". Use: "a clean null model for every alignment statistic" (L1943).
2. Pinned family (L1957, L1944): "pinning `v_{q'} = round(q'/6)`"; "m23 exhaustive in the pinned family (12,960)".
3. Bare alternation / `{5,7}`-admissibility (L1980-1984): the real machine's alternation words `(6,11,6)`, `(6,13,6)`, `(10,19,10)`, `(8,15,8)` tested for being "`{5,7}`-admissible".
4. Self-mirror 2-run / depth-2 slack (L2001-2005): "`F_2 >= 2 d_0` always, so `F_2 <= F + q'` can fail by that self-mirror 2-run alone"; slack measured "excluding wrap-pair members".
5. Section-view counterfactual (L2009-2014): "moving gear 13's teeth to ANY other `v`"; the tooth class compared "among the columns no gear but `s*` touches" against "the cofactor model `ln n / ln(n/s*)`".
6. `{5,7,11}` two-teeth space (L2019-2021): the phase vector `+-u'` ranked on "overcount" and "lone" among 11,550 members; "the degenerate `{5,7}` mirror space".
7. Case-split covering certificate (L2027-2031): "\"machine `y` has a fully blocked stretch of width `W`\" is a covering polytope with one 0/1 variable per phase tuple of every gear and pair; an infeasibility certificate is an exact rational DUAL proving `F(y) <= W` from the primes alone -- no census, no period, no word list. Fixing the phases of the `k` smallest gears (the CASE SPLIT) shrinks the position set; a certificate in every case certifies the rung."
8. Restricted covering vehicle `RelaxStar(gears, W, held, ws, openpts)` (L2041-2043): "runs the composed covering LP on `[0,W)` minus what the held gears strike minus the required-open positions."
9. `reflect` and `hits` (L2065): "`reflect(hits(q,r,W)) = hits(q, (1-W-r) mod q, W)` with `reflect(i) = W-1-i`".
10. Boundary-blocked translation and value classes (L2074-2077): "if `pos(ws+t) = pos(ws) - t` as subsets of `[0,W)` ... with `rho(i) = i - t`"; "the VALUE CLASSES of a case split are exactly the orbits of {mirror, translation}".
11. `L*(y)` (L2085): "(the level-2 Sherali-Adams threshold)"; "Vacuity ratio `L*/F`" (L2087).
12. Overlap-counting function (L2093-2095): "`f(L) = maxgroupkills(group,L) + sum over remainder of maxkills(q,L)`, and `f(L) >= L` is necessary for a run of `L` to be coverable".
13. Extremal covering, its incidences / efficiencies / multiplicity (L2101-2105): "the extremal covering leaves NO gear idle"; "146 incidences, 1.973 per position"; multiplicity histogram "`{1:56, 2:63, 3:37, 4:10, 5:5, 6:2}` at `y=31`".
14. Residual involution (L2113): "`R(o) = (L-2-o) - s (mod q)` broken by pre-assigning gear 5".
15. Pinned-gears lower-bound construction (L2119-2121): "pin every gear up to `z` at offset 0 and spend one gear from `(z,y]` on each remaining position".
16. Left-taut covering `Cov(L)` (L2127-2129): "`Cov(L)` holds iff there is a covering additionally leaving column `-1` unstruck by every gear; consequently every gear may drop its two offsets `q-2, q-1`."
17. CRT-tuple scan (L2134-2137): "quantifying over the CRT TUPLE with per-gear shifts gives the same 5,005 cases with every modulus a single digit and decision-tree depth `<= 13`."
18. `N(L)` and the covering-count bound (L2149-2151): "`N(L) <= P(1-d)^L`, whence `F_h(y) <= ceil(log P / -log(1-d))`".
19. The single pattern (L2160-2162): "the offset vector is exactly a single residue mod `P`, so the uncovered set is a TRANSLATE of the single pattern `{n : n, n+1 both coprime to P}`".
20. Exposure set `W_q(S)` (L2170-2172): "`W_q(S) = {s-1, s : s in S} mod q`, gear `q` is FORCED to strike one of `S` exactly when `W_q(S) = Z_q`".
21. Minimal forbidden configurations / gap words, the antidictionary (L2185-2196): spans by "restricting positions to multiples of 3 and minimising span"; "(Letters are gap/3.)" (L2196).
22. `w(S)` (L2204-2206): "`|W_q(S)| = w(S)` for every gear `q > span(S) + 1`", "seeing only size and adjacency, never placement".
23. `c_j(L)` (L2212-2214): "`N(L) = sum_j c_j(L) prod_{L < q <= y} (q - j)` with `c_j(L)` independent of `y`".
24. Gap identity, `G(L)`, hazard `h(L)` (L2238-2240): "`N(L) = sum over gaps g of max(0, g-L)`, so `G(L) = N(L) - N(L+1)` and `h(L) = 1 - N(L+1)/N(L)`".
25. `kappa(L)` and `C_y` (L2246-2252, L2262): "`C_y = prod(1 - 4/(q-2)^2)`"; "`kappa(L) = L - sum_{delta <= L} psi(delta) + small`".
26. Pair weight `psi` (L2257-2260): "`psi(delta) = 3C prod_{q | delta} (q-2)/(q-4) prod_{q | delta^2-1} (q-3)/(q-4)` with `C = 0.396880415`".
27. Repulsion form (L2269-2271): "`kappa(L) >= 1` says exactly that conditioning on an open column at 0 REDUCES the expected number of open columns in `(0,L]` by at least `d`".
28. Helpers (L2276-2279): "one offset serves two positions exactly when their distance equals that gear's tooth separation, i.e. `q | 3 delta - 1` or `q | 3 delta + 1`".
29. The domino, `rho(L)` (L2292-2294): "gear `q` blocks the adjacent pair `{o,o+1}` and no later position can share a domino with position 0".
30. Spread (L2299-2301): "every offset blocks between `2 floor(i/q)` and `2 floor(i/q) + 2` positions of a run of length `i`".
31. Sub-problems of smallest-gear-first splitting (L2307-2310): "removing the smallest gear splits `[0,L)` into its `q_1 - 2` open residue classes, each reindexing to an interval of length `L/q_1` with the remaining separations rescaled to `s_q q_1^{-1} mod q`".
32. The hole problem (L2324-2329): "in the HOLE problem gear 3 must AVOID the hole"; "`F_2(y) = 1 + max run coverable except for one interior position`".
33. Increment constant `C` (L2341): "`F_adjacent(y) ~ C sum_{3<=q<=y} q`".
34. Minimal admissible diameters `w(k)` (L2349-2351): "`w(k) = 2, 6, 8, 12, 16, 20, 26, 30, 32, 36, 42` for `k = 2..12`".
35. The route (A)(B)(C)(D)(E) (L2357-2362): word list / literal span / padded span / flank bound / both-flanks-maximal.
36. Literal-word margin (L2379-2380): "`min over each step's compatible words of F + q' - span - FS_max`".

### b. EXACT LAWS (statement, stated status)

1. J1 the family (L1940-1946): same period, same `prod(q-2)` openings, same per-gear density. Status "`[exact: exhaustive at m11..m19; m23 exhaustive in the pinned family (12,960)]`".
2. J2 record law family-wide (L1948-1953): "`max(F_2(M), max_{J>=3} Q*_J(M;q')) = F(M+q')` EXACTLY at every one of 27,570 counterfactual machines, zero exceptions." Status "`[exact: 27,570 members]`".
3. J3 increment law and budget inequality not generic (L1955-1962): increment law "violated by 13.3 / 13.9 / 14.5 / 21.7 / 22.3 per cent of members at 7->11 .. 19->23"; pinned: "0 / 0 / 1.1 / 6.5 / 5.7 per cent"; "the budget inequality itself fails at 0.00-0.56%". Status "`[exact: exhaustive m11..m19 and the full 142,560-member 19->23 family; a 601-member SAMPLE at 23->29]`".
4. J4 `L` not capped on the family (L1964-1970): "max `L` over the full family is 1, 3, 3, 3, 5 at 7->11 .. 19->23 against the real machine's 0, 1, 1, 1, 2". Status "`[exact: exhaustive at five steps, 165,584 rows]`".
5. J5 residual violators not a congruence on `F(M)` (L1972-1978): sensitivity "34.0% at 17->19 and 5.6% at 19->23"; "94.4% of residual violators are not congruent to a legal letter". Status "`[exact: pinned family, three steps]`".
6. J6 where the teeth enter `L` (L1980-1990): "`P(L>=3 | bare alternation {5,7}-admissible)` = 0.006 / 0.101 / 0.272 / 0.320 and `P(L>=3 | not admissible)` = 0.0000 / 0.0000 / 0.0001 / 0.0000 at 13->17 .. 23->29". Status "`[exact: exhaustive on the family; the necessity direction kernel-checked (`BareAlt.no_gapWord`)]`; an OBSERVATION with one exception class (the shifted letter `a+q'`), not a theorem."
7. J7 twin machine a low-`F` outlier (L1992-1999): "`F(twin)` sits at the 20.0 / 18.1 / 26.4 / 17.1 / 11.9 percentile at m11..m23". Status "`[exact: exhaustive m7..m23, pinned at m23]`".
8. J8 depth-2 slack and its one family failure (L2001-2007): "over 14,616 exhaustively enumerated old machines it fails at exactly ONE, `V(19)`'s `(1,1,4,3,5,2)` with `F = 26`, `F_2 = 50`, `d_0 = 25`". Status "`[exact: gated at 15,217 old machines]`".
9. J9 section-view counterfactual (L2009-2017): moving gear 13's teeth "leaves 3.6-3.8% MORE survivors than the real teeth, gear 7's 6.4%"; tooth class richer "by 1.160 (`s*=7`), 1.202 (13), 1.273 (31), against the cofactor model ... 1.138, 1.190, 1.271". Status "`[measured: 667 sections; a pre-registered prediction REFUTED]`".
10. J10 real phase vector not extremal for anything else (L2019-2023): "`+-u'` ranks 1716th of 11,550 on overcount and 2536th on lone". Status "`[exact: full enumeration]`".
11. K1 case-split covering certificate (L2027-2039): "ten rungs 7->11 .. 41->43, the eleventh 47->53 at `W = 171` by 8,077 certificates, tight `F` at five machines (`F(19) <= 25`, `F(23) <= 34`, `F(29) <= 43`, `F(31) <= 58`, `F(37) <= 88`)". Status "`[exact: rational duals re-checked from their own integers; kernel-transcribed at 19->23 (`CaseCert23`), 29->31 (`CaseCert31`), 31->37 (`CaseCert37`, 385 cases in 35 tiers) and three increment rungs (`IncCert23/29/31`)]`".
12. K2 restricted covering vehicle (L2041-2053): "scan-free exact `F_2(19) = 31` and `F_2(23) = 39`". Status "`[exact: rational arithmetic on every verdict ...]`; kernel-checked at the 19->23, 29->31 and 31->37 rungs."
13. K3 lowest-blocker identity (L2055-2062): "`1 + #{(a,b) : a<b, both strike x, no gear below a strikes x} = #{a : a strikes x}`". Status "`[kernel]`, NO AXIOMS (`CaseSplit.lowest6`, `lowest7`, `CaseSplit5.lowest5`, `degpos5/6/7`)".
14. K4 mirror as a symmetry of the certificate (L2064-2072). Status "`[exact: theorem with proof; gated at every gear of m11..m47 at W = 74, 95, 104, 132; 385/385 transcribed certificates re-verified from JSON alone at 31->37]`".
15. K5 boundary-blocked translation (L2074-2082): class counts "11 of 35 at m37 `W=95 k=2`; 14 of 35 at m41 `W=104 k=2`", "1,391 classes against 2,503 orbits" at m53. Status "`[exact: theorem; 484 translation transcriptions from 330 of 385 certificates, every one re-verified from JSON]`".
16. K6 pairwise convexity computes the record through m17, stops at m19 (L2084-2091): "`L*(y)` ... equals `F` exactly at m11, m13, m17 (7, 11, 18); at m19 `L* = 27` against `F(19) = 25`". Status "`[exact: soundness proved; every claimed bound carries an exact rational dual verified in integer arithmetic; the m19 SDP verdicts are numerical and flagged]`".
17. K7 overlap counting (L2093-2099): "`y=23: 34 true vs 50`; `y=29: 43 vs 135`; `y=31: 58 vs 1043`; vacuous from `y = 37`". Status "`[exact: certificate, measured to y = 43]`".
18. K8 extremal covering exhausts every gear (L2101-2108). Status "`[exact: witnesses at y = 19, 23, 29, 31]`".
19. K9 translation and reflection symmetry of coverings (L2110-2117): "`F(2,y) = 129, 174, 264, 273, 309`" at `y = 29..43`; "`F(2,47) = 354`, `F_k(47) = 118`". Status "`[exact: y <= 47; all eleven values y = 5..41 recomputed from L = 1 with the break in place, every one matching]`".
20. K10 elementary lower bound on the record (L2119-2125): "`F(2,y) >= max{L : |S(2,z) cap [0,L)| <= pi(y) - pi(z)}`". Status "`[exact: computable by finite check]`".
21. K11 left-taut equivalence (L2127-2132). Status "`[exact: exhaustive over ALL offset tuples, y = 11/13/17, at every L from 1 to F+2, zero mismatches]`".
22. K12 CRT-tuple scan technique (L2134-2138). Status "`[kernel-validated technique]`".
23. K13 machine certificates in the kernel (L2140-2147): machine 13 "`gap_le : b - a <= 11`, `pair_sum_le : c - a <= 16`, `gap11_realized`, `pair16_realized`, `alpha1_certificate`, `lemma1_at_13`, `tierA_forbidden`, `no_11_11_chain`"; machine 17 "`gap_le <= 18`, `pair_sum_le <= 25` (tight, 24 fails), `alpha1_certificate : 9(c-a) <= 9x18 + 4x19`, `lemma1_at_17`". Status "`[kernel]` (`Machine13.w11` and `w16` depend on NO axioms; machine 17's `w18All`/`w25All` -- an 85,085-tuple period scan -- need only `[propext]`)".
24. K14 covering-count conjecture (L2149-2156): "`N(L) <= P(1-d)^L`". Status "`[conjectured]`; verified with zero violations for every gear set containing 3 up to `P = 4.8e6`, and exhaustively at `y = 19, 23, 29, 31` over 4.8e6, 1.1e8, 3.2e9 and 1e11 offset vectors, worst ratio exactly 1.000000."
25. L1 CRT collapse (L2160-2168): "`F(2,y) = 1 + the maximum gap of that pattern`". Status "`[exact: proved (short CRT); the all-offsets-1 configuration attains `F(2,y)` exactly at y = 7..29, ratio 1.000 in all seven cases, the last by segmented sieve over 3.2e9 positions]`".
26. L2 exposure criterion "(the master rule)" (L2170-2174): "`#{m : every position of m+S is open} = prod_q (q - |W_q(S)|)`". Status "`[exact]`".
27. L3 minimal size law (L2176-2183): "gear `q` can be forced to strike one of `S` only if `|S| >= (q+1)/2`, and the bound is ATTAINED". Status "`[exact: proved with an attaining construction; exhaustive to q = 19, the construction checked for all 45 odd primes below 200]`".
28. L4 minimal span grows like `1.9q`; large gears force nothing new (L2185-2192): "`span = 6, 12, 18, 24, 30, 36, 42, 54, 60` at `q = 5..31`, ratio 1.20-1.94; gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`". Status "`[exact: minima by bitmask DP; the gear census exhaustive inside a box of word length 16, reproduced at a smaller box]`".
29. L5 minimal forbidden gap words of the small gears (L2194-2197): "gear 5 forbids ten (`11, 13, 16, 24, 31, 42, 61, 121, 151, 222`); gear 7 seventeen; gear 11 one hundred and seventy, of lengths 5 to 9; gear 13 has one of span 24." Status "`[exact: enumeration]`".
30. L6 admissibility is factor-closed (L2199-2202). Status "`[exact]`".
31. L7 factorisation law (L2204-2210): "`|W_q(S)| = w(S)` for every gear `q > span(S) + 1` (the threshold is `span+1`, not `span`)". Status "`[exact: verified with zero exceptions for L = 9, 12, 15, 18 against gear sets to 31 once the threshold was corrected]`".
32. L8 `c_j(L)` decomposition (L2212-2218). Status "`[exact: verified by reassembling N(L) at y = 13, 19, 23, 31]`".
33. L9 per-`J` recipe does scale (L2220-2227): "visits only 2, 4, 10, 19, 61, 181, 289, 721, 2548 subsets at `L = 1..39` against `2^39 = 5.5e11`; EVERY visited subset contributes". Status "`[exact: built and measured -- an explicit REVERSAL of the earlier \"does not scale\" judgement]`".
34. L10 tight `L` are a short fixed list (L2229-2236): "ranked, the tight starts are `1, 6, 3, 21, 15, 9, 24` with 30, 39, 45, 54 behind". Status "`[measured: y = 13..401; y=23 computed twice independently; y=29 and 31 over 3.2e9 and 1e11 offset vectors]`".
35. L11 gap identity and hazard form (L2238-2244): "the target `N(L) <= P(1-d)^L` is exactly `h(L) >= d` for every `L`". Status "`[exact: zero mismatches for gear sets {3,5,7} through {3,5,7,11,13,17}, 22,275 gaps in a period of 255,255]`".
36. L12 proved hazard cases and the extremal gear set (L2246-2255): "`L=1` is `C_y = prod(1 - 4/(q-2)^2) <= 1`, true term by term; `L=3` reduces to `prod(1-2/q)^2 >= prod(1-4/q)` ...; `L=6` uses `C = (8/3)B` exactly and `Y = 0` by the gear-5 law; `L=9` holds from `y = 17` with `y = 7, 11, 13` checked exactly in integers. `{3,5,7}` IS the extremal gear set". Status "`[exact: proved for every y at L = 1, 2, 3 in the column frame -- \"to my knowledge, the first cases of form (b) proved in the k-frame\"]`".
37. L13 pair weight `psi` (L2257-2267): "the MEAN of `psi` is exactly 3 (running means 2.6926 .. 2.99976 to `L = 3e5`)". Status "`[exact: closed form checked against direct pattern counts for 150 deltas at y = 19 and against measured kappa at y = 100003 for thirteen L; the closing inequality `sum psi <= L-1` verified over every block start to L = 5e6 (1.67M cases), minimum 1.6343 at L = 6]`".
38. L14 repulsion form (L2269-2274): "`v(1) = v(2) = 0` outright". Status "`[exact: identity; measured margins]`".
39. L15 helper condition (L2276-2282). Status "`[exact: zero mismatches over gears 5 to 299 and delta 1 to 39]`".
40. L16 adjacency annihilated at gear 3 (L2284-2290): "hence `h(1) = d/(1-d)` exactly". Status "`[exact; measured]`".
41. L17 the domino (L2292-2297): "`rho(L) <= rho(1)`". Status "`[exact: verified at every L up to F_h for y = 7..19, peak always at L = 1]`".
42. L18 spread lemma (L2299-2305). Status "`[exact: proved; measured for q = 5, 7, 11, 29]`".
43. L19 smallest-gear-first splitting (L2307-2314). Status "`[exact: algebra; sub-problem negative correlation measured with zero violations for {7,11,13}, {7,11,13,17}]`".
44. L20 divisor law for induced adjacency (L2316-2322): "gear `q` becomes adjacent at level `q_1` iff `q | 3q_1 - 1`". Status "`[exact: zero mismatches for every `q_1` up to 60 against all gears to 200; explicitly retained as correct arithmetic after the conclusion built on it was refuted]`".
45. L21 hole mechanism (L2324-2332): "`F_2 = 21, 33, 48, 75, 93, 117, 165` at `y = 7..29`, exact in all seven cases". Status "`[exact: mechanical account, validated against the pattern]`".
46. L22 maximal gaps strongly isolated, early form (L2334-2339). Status "`[measured: y = 19, 23, 29]`".
47. L23 increment constant `C` (L2341-2347): "`C` measured between 0.808 and 1.354"; "`C <= 1.8` suffices for every `y >= 29`". Status "`[exact: steps 2 and 3 elementary; C measured over thirteen exact values]`".
48. L24 the disjunction, priced (L2349-2355): "over `(43, 1849]` an 8-tuple of diameter 26 averages 1.192 primes, so some `m` must carry two -- verified directly, 666 such `m`, the best at `m = 1601` carrying 7 primes among the 8 offsets". Status "`[exact]`".
49. L25 route (A)-(E) as the archive left it (L2357-2365): "(A) ... PROVEN, formally partial (the enumeration is computed, not checked); (B) ... PROVEN and now universal over every even gap; (C) ... PROVEN, closed in the kernel at r19; (D) flank bound: OPEN, the sole gap; (E) both-flanks-maximal: PROVEN but later recorded OFF-TARGET." Status "`[as recorded at the end of round 19]`".
50. L26 (D) is the hypothesis localised, not weaker (L2367-2371): "equivalent to `incr_k <= q'`, localised to `<= 6` pinned words per step". Status "`[exact: equivalence; margins measured]`".
51. L27 (D) as a mid-tail x mid-tail pair-sum bound (L2373-2377). Status "`[open at every step; margin >= 0.19q' measured]`".
52. L28 margin trajectory, literal words (L2379-2384): "+12 (0.923q', word (4)), +10 (0.588, (6)), +12 (0.632, (13)), +14 (0.609, (8,15)), +20 (0.690, (10)), +16 (0.516, (10)) at 11->13 .. 29->31". Status "`[exact: full period, six steps]`".

### c. UNEXPLAINED REGULARITIES (zero or few exceptions, no mechanism given in the range)

1. L1948-1953: the record law holds "EXACTLY at every one of 27,570 counterfactual machines, zero exceptions"; called "STRUCTURAL" but no derivation in range; "whether the record law needs the mirror at all is untested (U18)".
2. L1967: "EVERY deepest word at every step is LITERAL." No mechanism given.
3. L1970: "the real machine is at or below the family median at every step" (for `L`). No mechanism.
4. L1981-1982: "`P(L>=3 | not admissible)` = 0.0000 / 0.0000 / 0.0001 / 0.0000 ... with 0 of 4 / 605 / 19,408 / 1,340 bare-letter `L>=3` words inadmissible"; "an OBSERVATION with one exception class (the shifted letter `a+q'`), not a theorem" (L1987-1988).
5. L1992-1999: twin machine at the 11.9-26.4 percentile of `F`, "never the minimum", placement "STRENGTHENS WITH DEPTH"; "the mechanism is OPEN with three candidates dead" (L1999).
6. L2002-2005: `F_2 <= F + q'` "fails at exactly ONE" of 14,616 machines; "the only depth-2 failure mode found is the self-mirror 2-run".
7. L2011: "all moved positions agree with each other" (section-view counterfactual); mechanism given only for the sign: "it explains the SIGN, not the size" (L2016-2017).
8. L2060-2062: "`n_ab = 0` for 96.4% of the gear-index-1 columns at 29->31".
9. L2101-2105: "the extremal covering leaves NO gear idle"; "average multiplicity matches `2 sum 1/q` almost exactly".
10. L2152-2154: covering-count bound "verified with zero violations for every gear set containing 3 ... worst ratio exactly 1.000000"; status "[conjectured]".
11. L2187-2188: "gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`" (inside a box of word length 16).
12. L2229-2233: tight starts "the same small absolute values for every gear set, stable from `y = 13` through `y = 401` and FROZEN in order from `y = 199`"; status measured.
13. L2244: "the hazard is NOT monotone -- `h` dips at `k = 3, 6, 8, 9` in every set tested."
14. L2260, L2264-2265: "the MEAN of `psi` is exactly 3"; "the closing inequality `sum psi <= L-1` verified over every block start to L = 5e6 (1.67M cases), minimum 1.6343 at L = 6".
15. L2271-2272: repulsion margin "measured `3 - 104/L` at `L = 5e6` -- a margin of about 30x at large `L`"; "\"the repulsion is measurable but not yet bounded\"" (L2274).
16. L2295: hazard "peak always at L = 1" for `y = 7..19` (the domino is given as mechanism; the limit says "true jointly and false per gear", L2296).
17. L2311-2312: "sub-problem negative correlation measured with zero violations for {7,11,13}, {7,11,13,17}".
18. L2334-2336: "the gaps either side of a maximal gap are minimal -- `(2,2)` at `y=29`; `(2,2), (2,3), (2,5)` at `y=19`; `(1,5), (3,3), (5,1)` at `y=23`" (later line: "CORRECTED -- isolation does NOT explain `F_2`", L2338).
19. L2341-2342: "`C` measured between 0.808 and 1.354" over thirteen exact values.
20. L2380-2382: "the absolute margin GROWS, the relative margin sits in a flat band `[0.52, 0.92]q'` with no downward trend"; L2376 "margin >= 0.19q' measured".
21. L1956-1957: increment-law violation share "GROWING with the machine" (13.3 -> 22.3 per cent); pinning drops it; no mechanism beyond "THE NEW GEAR'S TOOTH POSITION carries most of it" (L1959).
22. L2071-2072: "the float solver found a different dual 124 times of 385" (recorded, no account).

### d. OWNER'S WORDS

None. No sentence in lines 1938-2384 is attributed to the human. The range does carry quotation
marks around phrases with no attribution (they read as quotes from the archive documents named under
"Where"); listed for traceability only:
- L2098-2099 "overlap counting done this way is the period scan wearing a disguise" ([Ar] `twin-prime-program.md` 19).
- L2107-2108 "the capacity bound is close to achievable and its failure is not slack".
- L2124-2125 "the algorithm's structure yields elementary lower bounds easily and upper bounds not at all".
- L2167 "the exhaustive offset searches explore TRANSLATIONS, not designs".
- L2241-2242 "the cleanest form the open problem has taken: no offset vectors, no coverings, no separations, and no sub-problems".
- L2253 "to my knowledge, the first cases of form (b) proved in the k-frame".
- L2254-2255 "they are the easy sliver".
- L2274 "the repulsion is measurable but not yet bounded".
- L2296 "the statement is true jointly and false per gear".
- L2304-2305 "usefulness is not the only thing conditioning responds to: WHERE an offset blocks matters as well as how much".
- L2331-2332 "it is not an argument for boundedness, and the `y = 29` value shows why one should not claim boundedness from it".
- L2016 mentions "a pre-registered prediction REFUTED" without saying whose prediction or what it was.

### e. CLOSINGS

1. L1961-1962, class (i): "no argument using only \"same gears, same density, symmetric teeth\" can prove the increment law." Refuting data in the entry: "violated by 13.3 / 13.9 / 14.5 / 21.7 / 22.3 per cent of members" (L1956).
2. L1967-1969, class (i): "any proof that `L` is bounded must use the teeth -- CRT, the mirror, T2/T3, R89/R90 and the record law all hold at every member." Instance: "the `L = 5` member is `V(19)`'s `(1,2,5,2,1,5)` with `v_23 = 9`, word `[5,18,5,18,5]`, residues mod 23 alternating 16, 21" (L1965-1967).
3. L1972-1978, class (i): "The residual violators are not a congruence on `F(M)`" ("[S] refuted list"). Data: "sensitivity 34.0% at 17->19 and 5.6% at 19->23; the best predictor of that form reaches 57.9% balanced accuracy"; "`H1` HOLDS at m31 while all three of m31's failing rows fail there."
4. L1999, class (v) within this range: "the mechanism is OPEN with three candidates dead." The three candidates and the reasons are not given in the range.
5. L2016, class (i): "a pre-registered prediction REFUTED" by "moving gear 13's teeth to ANY other `v` leaves 3.6-3.8% MORE survivors than the real teeth" (L2010-2011).
6. L2019-2023, class (i): "\"special point of phase space\" means only \"the census is deterministic\""; "a negative." Instance: "ranks 1716th of 11,550 on overcount and 2536th on lone".
7. L2037-2039, class (i) for the instance, stated as a general impossibility: "cost is a PRIMORIAL in `k` (1, 5, 35, 385, 5005, 85085 cases); and `W_inc - F(q')` is negative at exactly one corpus step (31->37), where no sound method can certify at any `k`."
8. L2051-2053, class (i): "NOT exact -- nine unrealised cells at m19 spans 28 and 30 are not certified, four with exact in-polytope witnesses (genuine integrality gaps); one of the nine is `(15,15)`, the self-mirror split."
9. L2081-2082, a closing REVERSED: "the boundary condition is invisible to a test of \"every case\", which is why round 29 wrongly recorded \"it is not a translation\"."
10. L2084-2091, class (i) with "provably": "Pairwise convexity computes the record through m17 and provably stops at m19"; "at m19 `L* = 27` against `F(19) = 25`, `V(25) = V(26) = 0`, and PSD does not repair it"; "three certificate families (potentials, covering duals, moment hierarchies) fail along the SAME axis -- arity, not convexity."
11. L2095-2099, class (i): overlap counting "`y=31: 58 vs 1043`; vacuous from `y = 37`"; "\"overlap counting done this way is the period scan wearing a disguise\"".
12. L2105-2108, class (i), and class (iv) by its wording: "why capacity bounds fail -- a counting bound needs `mult` to exceed `2 sum 1/q ~ 2 log log y` while measured `mult ~ 2`"; "\"the capacity bound is close to achievable and its failure is not slack\"".
13. L2117, no class (i)-(iv) named; stated reason is reach: "`y = 53` is out of reach this way."
14. L2124-2125, class (i): "still a factor of 3 below the truth -- \"the algorithm's structure yields elementary lower bounds easily and upper bounds not at all\"" (data L2121-2122: "`y=29 -> 53` (true 129)").
15. L2131-2132, refuting instance not quoted: "UNSOUND combined with the mirror-canonical `o5` halving; the canonicalisation was removed."
16. L2147, no class (i)-(iv) named; stated reason is cost: "kernel-evaluation cost, not mathematics, is the barrier past this size."
17. L2154-2156, class (i) without a quoted instance: "it FAILS for gear sets omitting 3, and the mechanism is adjacency annihilation at `q = 3`".
18. L2166-2168, class (ii), cited "[Ar] `status.md` 4a, `handover.md` 3.17": "\"the exhaustive offset searches explore TRANSLATIONS, not designs\"; any argument appealing to choosing offsets cleverly is appealing to a translation."
19. L2191-2192, class (i): "THE ANTIDICTIONARY IS NOT FINITE -- at both box widths the longest minimal forbidden word equals the box length and the per-length count is still rising."
20. L2224-2227: "an explicit REVERSAL of the earlier \"does not scale\" judgement" (a closing reversed), followed by a new stop: "one condition per `L`, and the tight `L` do not terminate -- the NUMBER of conditions still grows like `F_k ~ 0.055 y^2`."
21. L2254-2255, no refuting instance; stated reason: "no uniformity in `L` -- \"they are the easy sliver\"."
22. L2265-2267, class (iv) by its wording: "an expansion in `d` at fixed `L` -- it controls `L << 1/d` while the records live at `L d ~ 8-18 and growing` (THE REGIME GAP); closing it needs control of an AVERAGE, not a mechanism."
23. L2281-2282: "it governs the `L = 2` violation but not the general step." No instance.
24. L2289-2290, class (i): "it controls the bound at `L = 2` exactly, not at every `L`; in the column frame five of the twelve distances 1..12 are positively correlated for `{5,7,11,13}`."
25. L2296-2297, class (i) for the per-gear form: "\"the statement is true jointly and false per gear\" -- per-gear conditional marginals RISE under conditioning, by up to 63%."
26. L2313-2314, class (i) without a quoted instance: "the correlation statement it needs is unproved, and the sub-problem's own bound genuinely FAILS for some induced separations."
27. L2319-2322, refutation stated, instance not quoted: "explicitly retained as correct arithmetic after the conclusion built on it was refuted"; "the CONCLUSION drawn from it was refuted."
28. L2331-2332, class (i): "\"it is not an argument for boundedness, and the `y = 29` value shows why one should not claim boundedness from it\"" (`F_2 = ... 117, 165` at `y = 23, 29`, L2329-2330).
29. L2338-2339, class (i): "CORRECTED -- isolation does NOT explain `F_2` (at `y=29`, `F_2 = 55` comes from `(30,25)`), and `F_2 - F` doubles at `y = 29`."
30. L2346-2347, class (i) for per-step bounds: "`C` is NOT monotone and its supremum is not established; per-step bounds cannot deliver it (the gear-37 step reaches `2.432q`), so the constant must be argued in aggregate."
31. L2353-2355, class (i): "in that same range the truth is a gap of 2 with 50 twin pairs present, while the framework yields only a gap of 26."
32. L2361, class (v) within this range: "(E) both-flanks-maximal: PROVEN but later recorded OFF-TARGET." No reason given in range.
33. L2377, class (iii), by an internal label: "still Wall V, no prime input."
34. L1945-1946: "the rows are NESTED, so they are not independent draws and no p-value is claimed." (a limit on use of the family; no line closed, recorded for completeness).

### f. LOOSE ENDS (not picked up later inside the range)

1. L1953: "whether the record law needs the mirror at all is untested (U18)."
2. L1960-1961: "a 601-member SAMPLE at 23->29" (the only non-exhaustive row of J3).
3. L1999: "the mechanism is OPEN with three candidates dead." (why the twin machine is a low-`F` outlier)
4. L1998: "the BUDGET SLACK is UNDISTINGUISHED (59.0 / 37.2 / 49.3 percentile)".
5. L1987-1988: J6 is "an OBSERVATION with one exception class (the shifted letter `a+q'`), not a theorem."
6. L2051-2053: "nine unrealised cells at m19 spans 28 and 30 are not certified".
7. L2081: "prior-art check not run" (boundary-blocked translation).
8. L2089-2090: "the m19 SDP verdicts are numerical and flagged".
9. L2117: "`y = 53` is out of reach this way."
10. L2151-2156: covering-count conjecture "`[conjectured]`"; "any proof must use that and the SEPARATIONS; the bound actually needed is far weaker (`rho <= exp(-2 log P / y^2)`)."
11. L2191-2192: "the per-length count is still rising" (antidictionary).
12. L2226-2227: "the tight `L` do not terminate".
13. L2235-2236: "the falsification test is whether the tight list keeps growing with `y`; it has not through `y = 29`."
14. L2266-2267: "(THE REGIME GAP); closing it needs control of an AVERAGE, not a mechanism."
15. L2274: "\"the repulsion is measurable but not yet bounded\"."
16. L2313: "the correlation statement it needs is unproved".
17. L2346: "its supremum is not established ... the constant must be argued in aggregate."
18. L2358: "(A) ... formally partial (the enumeration is computed, not checked)".
19. L2361, L2364-2365: "(D) flank bound: OPEN, the sole gap"; "(D) is open for twins, hence for every even gap -- it is THE SAME open lemma".
20. L2376: "`[open at every step; margin >= 0.19q' measured]`".
21. L2383-2384: "the PADDED tier at 31->37 has its own minimum, `+7 = 0.19q'` -- a different object; neither is shrinking."

### g. CONSTRUCTION ARGUMENTS (and the line where each stopped)

1. L1948-1952: because the record identity holds at every family member, "the identity that computes `F(M+q')` from the machine below is STRUCTURAL; only the SIZE of `Q*_J` is arithmetic". Stopped at L1953: "the family is mirror-SYMMETRIC; whether the record law needs the mirror at all is untested (U18)."
2. L1983-1984: "The real machine's alternation is NOT admissible at 13->17 `(6,11,6)`, 17->19 `(6,13,6)`, 23->29 `(10,19,10)` -- so its `L <= 2` there is decided by gears 5 and 7 alone -- and IS admissible at 19->23 `(8,15,8)`." Stopped at L1987-1990: "an OBSERVATION with one exception class ..., not a theorem"; "the two channels are near-orthogonal and explain together only 36-42% of `L`'s variance; `L` is NOT monotone in the letter size."
3. L2001-2002: "`F_2 >= 2 d_0` always, so `F_2 <= F + q'` can fail by that self-mirror 2-run alone". Stopped at L2004-2007: "the only depth-2 failure mode found is the self-mirror 2-run -- exactly the one depth at which the mirror lever needs a hypothesis"; "the real machine's depth-2 slack is ORDINARY".
4. L2012-2015: "Mechanism, parameter-free: among the columns no gear but `s*` touches, the tooth class is richer than every other" so "the real machine removes more survivors than any counterfactual teeth would, in every section." Stopped at L2016-2017: "it explains the SIGN, not the size; it is the section-view face of the period result."
5. L2044-2047: "Prescribing open positions does not just shrink the obligation, **it DELETES BRANCHES OF THE CASE SPLIT for free**: ... 413 are killed outright because gear 5 has NO phase leaving all three required-open positions open." Stopped at L2051-2053: "NOT exact -- nine unrealised cells at m19 spans 28 and 30 are not certified".
6. L2055-2059: lowest-blocker identity, "if some gear strikes column `x`, then `1 + #{(a,b) ...} = #{a : a strikes x}`", giving "the whole recursion row of the covering certificate". Stopped at L2060-2062: "a pointwise counting identity; ... the row is numerically almost entirely a Kounias row at the smallest free gear."
7. L2064-2068: the mirror maps the case at `ws` to the case at `(1-W-ws) mod q` with "reflected position sets, isomorphic relaxations and equal `V*`"; "every level has exactly one self-mirror case." Stopped at L2071-2072: "a free factor 2"; "the transcription is a genuine SECOND certificate".
8. L2074-2079: boundary-blocked translation; "the VALUE CLASSES of a case split are exactly the orbits of {mirror, translation}". Stopped at L2081: "prior-art check not run"; gain stated as "a further 1.8x at m53".
9. L2086-2087: "**Every certificate of `F(19) <= 26` must use THREE-gear information.**" Stopped at L2090-2091: "three certificate families ... fail along the SAME axis -- arity, not convexity."
10. L2110-2113: "shifting every offset by `t` maps coverings to coverings, so `t` can be chosen to put gear 3 at offset 0 (a factor of 3); reversing the run maps `q`'s blocked pair to another adjacent pair, so coverability is reversal invariant". Stopped at L2117: "`y = 53` is out of reach this way."
11. L2127-2129: "`Cov(L)` holds iff there is a covering additionally leaving column `-1` unstruck by every gear; consequently every gear may drop its two offsets `q-2, q-1`." Stopped at L2131-2132: "UNSOUND combined with the mirror-canonical `o5` halving; the canonicalisation was removed."
12. L2160-2164: "the offset vector is exactly a single residue mod `P`, so the uncovered set is a TRANSLATE of the single pattern ... with no design search." Stopped at L2166-2168: "any argument appealing to choosing offsets cleverly is appealing to a translation."
13. L2170-2172: "gear `q` is FORCED to strike one of `S` exactly when `W_q(S) = Z_q`". Stopped at L2174: "adjacent (halved) frame."
14. L2176-2179: "gear `q` can be forced to strike one of `S` only if `|S| >= (q+1)/2` ...; ANY `(q-1)/2` positions can be simultaneously open to gear `q`, whatever their spacing." Stopped at L2182-2183: "existence of a simultaneously-openable set, not its position inside the window."
15. L2187-2189: "gears 29 through 47 contribute ZERO minimal forbidden configurations beyond those from gears `<= 23`"; "which gears can add new local obstructions -- only the small ones." Stopped at L2191-2192: "THE ANTIDICTIONARY IS NOT FINITE".
16. L2204-2207: gears above `span+1` see "only size and adjacency, never placement. **All placement dependence lives in the gears at or below `span(S)+1`.**" Stopped at L2209-2210: "caught by check, not inspection."
17. L2220-2223: "the `2^L`-subset sum for `c_j(L)` is zero the moment one gear has `W_q(T) = Z_q`". Stopped at L2226-2227: "the tight `L` do not terminate -- the NUMBER of conditions still grows like `F_k ~ 0.055 y^2`."
18. L2257-2258: "only `delta = 0 mod 3` contributes (the gear-3 law reappearing term by term rather than imposed)". Stopped at L2265-2267: "THE REGIME GAP".
19. L2276-2279: "the helpers at distance `delta` are exactly the prime divisors of `3delta -+ 1`, at most `2 log_2(3delta+1)` of them ..., NEVER all `pi(y)`." Stopped at L2281-2282: "it governs the `L = 2` violation but not the general step."
20. L2284-2288: adjacent positions "forbid only three (factor `1 - 3/q`...) -- but at `q = 3` that factor is exactly 0"; "hence `h(1) = d/(1-d)` exactly." Stopped at L2289-2290: "it controls the bound at `L = 2` exactly, not at every `L`".
21. L2292-2294: "the first step of a blocked run is the cheap one, because gear `q` blocks the adjacent pair `{o,o+1}` and no later position can share a domino with position 0." Stopped at L2296-2297: "true jointly and false per gear".
22. L2299-2303: "a spread of at most 2, whatever `i` and `q` ... so conditioning cannot concentrate." Stopped at L2304-2305: "WHERE an offset blocks matters as well as how much".
23. L2307-2311: "gear 3 leaves exactly ONE sub-problem, gear 5 three, gear 7 five"; "the whole bound follows from one correlation statement." Stopped at L2313-2314: "the correlation statement it needs is unproved, and the sub-problem's own bound genuinely FAILS for some induced separations."
24. L2316-2318: "gear `q` becomes adjacent at level `q_1` iff `q | 3q_1 - 1` ..., at most `log_2(3q_1)` of them." Stopped at L2321-2322: "the CONCLUSION drawn from it was refuted."
25. L2324-2328: "in the HOLE problem gear 3 must AVOID the hole, leaving exactly one admissible offset, so the class left to gears `>= 5` is FORCED ... **The hole buys exactly one position of slack**". Stopped at L2331-2332: "it is not an argument for boundedness".
26. L2342-2343: "since the odd primes are a subset of the odd numbers, `sum q <= (y^2+2y-3)/4` with NO prime counting, so `C <= 1.8` suffices for every `y >= 29`." Stopped at L2346-2347: "its supremum is not established; per-step bounds cannot deliver it".
27. L2037-2039: "`W_inc - F(q')` is negative at exactly one corpus step (31->37), where no sound method can certify at any `k`." (stated as a stop, no further line)

---

## Document 2: docs/proof-search/alignment-rules.md, lines 1-2220 (whole file)

Title (L1): "Alignment of openings: what the project already knows". Self-description (L3-9): "Editor's
merge of three harvests -- `research/alignment/harvest_shared.md` (85 entries ...), `research/alignment/harvest_lanes.md`
(92 entries ...) and `research/alignment/harvest_archive.md` (253 entries ...). Nothing here is new.
Every statement is one the record already makes; every one carries its status and a pointer. ...
where they disagree, both are printed and the disagreement is named." Sections: 0 How to read this;
1 The columns and one gear; 2 Adding a gear to a machine; 3 The record of the bigger machine, from
the smaller one; 4 Where the openings are inside the window; 5 What needs the real teeth: the
counterfactual family; 6 The ceilings on the record; 7 The picture put together; 8 Refuted alignment
claims; 9 Gaps the record names; Appendix (pointer to the index file, L2216-2220).

### a. OBJECTS

1. Column (L17-18): "A **column** `k` is the pair `6k-1, 6k+1`. Gears 2 and 3 are built into the columns, so the machine starts at gear 5."
2. Gear, teeth, openings (L20-22): "Gear `q` **strikes** column `k` iff `k = +u_q` or `k = -u_q` (mod `q`), where `u_q = 6^{-1} mod q = round(q/6)` and `6 u_q = q -+ 1`. Those two residues are the gear's **teeth**. The other `q-2` residues are the gear's **openings**."
3. Machine (L24-25): "`M = {5..y}` has one gear per prime up to `y`. Its **openings** are the columns every gear leaves open: `prod (q-2)` of them per period `P = prod q`."
4. Window and kernel route (L27-29): "its certified range -- the columns whose numbers lie below the square of the next prime. The **kernel route** is that a machine opening lying in `(y, y^2]` IS a twin pair".
5. Section (L31): "the window's new part, `p^2 < 6k+1 < q'^2`, where `p` is the previous gear."
6. Stretch (L33): "a run of consecutive columns anywhere in the period."
7. Record `F(M)` and `F_j(M)` (L35-37): "the longest stretch with no opening, in the max-gap convention"; "`F_j(M)` is the largest sum of `j` consecutive gaps".
8. Alignment (L39-41): "the gears' openings coinciding at a column. The live question is where and when a new gear's openings line up with the openings of the machine below it, inside the window."
9. Budget inequality (L43-44): "`F(M + q') <= F(M) + q'`. It is the **target**."
10. Status tags `[kernel]`, `[exact: <scope>]`, `[measured: <scope>]`, `[conjectured]` (L52-57): "A measurement never becomes a law here, however many machines it holds at."
11. J-run (L61-63): "a run of `J` consecutive gaps of `M` (equivalently a stretch spanning `J+1` consecutive openings) ... In this document that object is a **J-run**".
12. `F_2(M)` versus `F(2,y)` (L67-70): "`F_2(M)` is the depth-2 spectrum ... `F(2,y) = 3 F(y)` is the member-unit twin ladder in the adjacent (halved) frame."
13. Blocked-count convention (L74-75): "`F_bc = F - 1`".
14. Letters (L79-83): "`u' = round(q'/6)`, `c = 6^{-1} mod q'`, `d' = 2u' = 2c`, `a = d'`, `b = q' - a`"; "A gap value `v` is a **legal letter** iff `v mod q' in {0, +a, -a}`; `0 mod q'` is **padded**, `+-a` **literal**. `L(M)` is the length of the longest realised legal word".
15. Shield, short umbrella, long umbrella (L101-105): "`k = 0 mod q` is not a tooth"; "short umbrella (length `2u'-1` ...)"; "long umbrella has length `q - 2u' - 1`".
16. Twin-gear shared tooth and its four CRT classes (L134-137): "the four CRT classes `k = +u', -u', +u'(p+1), -u'(p+1) (mod p(p+2))`".
17. Antipodal columns and `W_1(g)` (L157-164): "The antipodal columns `(P +- 1)/2`"; "`W_1(g)` (the count of gaps of length `g` per period)".
18. Double-kill columns, product blocks, crossed kills, crossed cloud (L195-202): "exactly **4** double-kill columns: the CRT lifts of the four sign choices"; "a **crossed cloud** of `2^n - 2` mixed lifts".
19. Corridor `E_35` and carrier (L220-224): "`E_35 = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}`"; "base residues whose partial sums all stay in `E_35` (the **carrier**)".
20. Copies / laps and the phase bijection (L287-291): "period `P q'`, which is `q'` **copies** (laps) of the old pattern laid end to end"; "`j -> -u' - jP (mod q')` is a **bijection** of `Z_{q'}`".
21. Turn law daughter classes (L300-302): "an open class `k_0` ... spawns `q'` daughter classes `k_0 + tP`, of which exactly two are struck ... and `q'-2` survive, the shield-child among them."
22. Class tree and the sideways step (L306-318): "a node at level `i` is a residue class mod `P_i`"; "**the sideways step**: following open branches controls OPENNESS, not POSITION."
23. Two-class set and chain depth `D_g` (L331-335, L548-549): "a common two-class set `{r, r+d_g} mod g`"; "`D_g` = the longest run of consecutive lower openings whose residues lie in one two-class set".
24. Merge transform (L355-357): "Every gap of `M + q'` is either a gap of `M`, or the merge of a MAXIMAL run of consecutive `M`-openings all struck by one phase of `q'`."
25. Alphabet `Lambda(M)` (L366-368): "`Lambda(M) = {v <= F(M) : v = 0 or +-2c mod q'}`, about `3F/q'` letters."
26. Padded link and supply (L416-427): "A link is **padded** iff its two openings share a residue mod `q'` -- the same tooth, one lap apart"; "`supply(M,q') = hist_M[q']`".
27. Padded-link shape (L438): "Two padded links separated by `j` literal links".
28. Firing residue and fuel site (L459-463): "a SINGLE firing residue"; "every fuel site fires exactly once, at the closed-form address `j = (fire - p) P_old^{-1} (mod q')`".
29. Sparing count and chain multiplicity (L474-476, L484-486): "SPARED in exactly `q' - |X u (X+s)| (mod q')` copies"; "The number of copies in which a run of `k >= 2` consecutive lower openings is struck ENTIRELY".
30. Dictionary `D_m(M)` (L490-491): realised `m`-tuples of consecutive gaps.
31. Realisability CSP (L502-507): "by CRT a column IS a phase vector `(a_q)`"; conditions "(open)" and "(cover)".
32. Layer and its novel workload (L522-526): "One layer is one prime retiring into the working set, horizon advancing `y^2 -> y'^2`."
33. Shadow law object (L532-533): "a gear supplies nothing below `q^2` -- its ledger line opens at `q^2`."
34. Record law, phase reduction (L546-551): "`F_bc(M+g) + 1 = max over such runs (over all phases r) of (gap before) + (run span) + (gap after)`".
35. Nested next-opening formula (L573-576): "`nextG x = nextM^[k+1] x` when the first `k` lower openings after `x` are hits and the `(k+1)`-st is not".
36. Word-legal spectrum `Q*_J` (L716-718): "each middle in `V = {0, +s, -s} mod q'` AND the letter word T3-alternating".
37. `k`-site; word list `W(q')`, compatible word, `FS_max` (L609-618): "a `k`-site is `k` consecutive old openings whose spacing word is a legal killed word of `q'`"; "`FS_max(w;M) = max over occurrences of w of (gap before + gap after)`".
38. Deletion ladder (L636): "`F_j(M) <= F(M + the next j-1 primes)`".
39. Lap-phase transfer (L654-657): "`k |-> (k mod P, (k mod q_1, ..., k mod q_r))` is a bijection".
40. `J_max`, `A_kill` (L668-669): "`J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`".
41. Qualifying spectrum `Q_j` (L706-707): "`Q_j(M; a)` = max sum of `j` consecutive gaps whose `j-2` middles are all `>= a = 2u'`."
42. Spectrum-plus-depth certificate (L724-726): "`F(M+q') <= max_{2 <= J <= J_max} F_J(M)` with `J_max = A_kill + 1`".
43. `Phi_J`, `m_min(J)`, `Delta_J`, `eps(v)` (L747, L754, L758-759): "`Delta_J = Q*_J - F_2(M)`"; "`eps(v) = Phi(u) - Phi(v) - x` for a realised legal word `v = u.x`".
44. `PSORD`, `S`, `L_bare`, `L_pad` (L803-805, L831-832): "`L_bare(M) <= PSORD(q' mod 210) <= 5`"; "`L_pad` the longest realised legal word using at least one non-bare letter".
45. Literal chain / literal cap / Polignac cap (L812-815, L824-826): "A literal chain (built purely from the gear's own two teeth, every member in the corridor `E mod 35`)".
46. `EXPCAP` (L839-840): "`EXPCAP(M) = max{m : S_m > 0}`".
47. Killer profile and `y*` (L844-846): "`y*`, the smallest gear prefix whose OPEN constraints make the CSP infeasible."
48. Independent-letter model and exact null for `L` (L859-861, L869-870): "the T3 alternation transfer matrix (growth rate `p0 + sqrt(p+ p-)`)"; "Exact finite-automaton expectations of the longest legal run over `N = prod(q-2)` gaps."
49. Kleene matrix `K` (L883-885): "On states `(opening index i, tooth s)` ... `F(M+q') = L (x) K* (x) R` in max-plus."
50. Potential `h` (L889-892): "three ONE-STEP, ONE-OPENING inequalities: `(C1) h(i,s) >= d_i`; `(C2) h(i,s) >= d_i + h(i+1,s')` ...; `(C3) d_{i-1} + h(i,s) <= F(M) + q'`."
51. Survivor generator `SIGMA` (L900-904): "`F_j(M+q') = L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R`".
52. Increment law (L916): "`F(M + q') - F_2(M) <= s_min(q') = min(2u', q' - 2u') = 2u'`."
53. Triple inequality and `Delta_3` (L942-944).
54. Record genealogy / ancestor (L1001-1003): "the `M`-openings inside `(k, k+F)` are the deleted chain and the ancestor is the `(L+1)`-gap run they cut."
55. Mirror involution, sign involutions, self-mirror run (L1023-1039).
56. `d_0`, wrap gap (L1072-1074): "`wrap = P - x_{N-1} = x_1 = d_0`, `= 2,3,3,5,5,5,7,7,7,10` at m7..m41."
57. Kernel window `W`, square gate, pseudo-twin (L1090-1098): "`k in (q/6, W]`, `W = (q'^2-1)/6`"; "halts at the first `q` with `q^2 - 2` prime (the **square gate**)".
58. Divisibility lattice of a section (L1176-1179): "`K_s(p -> q') = s x { m in (p^2/s, q'^2/s) : no prime factor below s }`"; "`blocked(p -> q') = union over s of s * open_{<s}((p^2/s, q'^2/s))`".
59. Provenance and death rung (L1172-1174, L1196-1203).
60. Walk from `q^2`, layered closure (L1216-1223): "the layered closure `W_g = W_{g-} + hits of g`".
61. Onset lag `L0(y)` and `L*` (L1237-1238): "the lag from the window's start to the first column with BOTH members composite"; "`L* = 27129`".
62. Whole anchor cycles (L1246-1248): "A cycle `j` (three whole twin slots) is untouched by gear `q` iff `j mod q` avoids six residues".
63. Tooth-counterfactual family (L1258-1263): "keeps the gears and the mirror symmetry (teeth at `+-v_q`) and lets `v_q` range over `{1..(q-1)/2}`."
64. Admissible `(a,b,a)` (L1310-1311).
65. `CORRCAP(q', F)` (L1386-1387): "the longest T3-legal word with values `<= F` whose prefix-sum walk stays inside `E mod 35`".
66. Counter chain (L1401-1402): "`A_m >= S_m = S^(0)_m >= S^(2)_m >= S^(4)_m >= D_m` (abstract T3 words; exposure survivors; Bonferroni depth-`s`; realised)"; "`E_0(w) = prod_g c_g(X)`" (L1405).
67. `L*(y)` (L1415): "`min{L : the level-2 (Sherali-Adams) covering relaxation proves RUN(L) impossible}`".
68. Depth-2 slack `S_2`, the 2F wall (L1445-1447): "`S_2 = F + q' - F_2`".
69. Coverability spectrum `COV(M)` (L1462-1463): "`{ L : an interval of L consecutive columns is coverable by the gears 5..M, with both flanking columns spared }`".
70. Renewal factor and renewal ladder (L1471-1482): "a closed-form lower bound on `P(no opening strictly between | both endpoints exposed)` at separation `v`".
71. Jacobsthal-square condition (L1519-1521): "`8F <= q'^2 - (eps + 12) q' + 16`, `eps = F_2(M) - F(M)`".
72. `Ghat` (L2046-2047): "the gap-weighted opening transform `Ghat(m) = sum_o g(o) e(-mo/P)`".

### b. EXACT LAWS (statement, stated status)

Section 1 (columns and one gear)
1. Tooth rule (L91-97): strikes iff `k = +-u_q (mod q)`; tooth distances `2u_q` or `q - 2u_q`. "`[kernel]` (`TwoTeeth.kill_spacing`, `kill_spacing_min`, `kill_period`, `teeth_letters`, `gear_side`), asserted numerically for every prime gear `5..199` and to `q = 100000`".
2. The shield (L101-106): "`[exact: gears 5..47, tabulated to 1009]`".
3. Self-blocking law (L107-112): "every gear strikes the column that contains itself." "`[exact: gear table 5..47]`".
4. Teeth never adjacent (L113-119): "`[kernel]` (`AnchorChain.neighbour_of_hit`, from `6u = 1` alone, every gear at once)"; "`P(x+1 open | x is a g-hit) = P(open) * g/(g-2)`" "`[exact: full period {5..23}]`".
5. Incoming gear's letters (L123-130): "`3a = q' -+ 1` exactly". "`[kernel]` (`TwoTeeth.teeth_letters`)"; "asserted at all 2,258 primes `11..20000`"; "(`LiteralCap.s_eq`)".
6. Tooth sharing between twin gears, and R6 the roots-of-unity law (L134-144): "column `k` is struck by both `q` and `q'` iff `36 k^2 = 1 (mod q q')`". "`[kernel]` (`Polignac.twin_product_slot`, `Corridor.product_slotOf`, `twin_product_pin`, `twin_pin_self_block`, `twin_pin_le`, `twin_split_class_iff`, `twin_mirror_slot`, `own_slot_pin_gap_two`); `[exact: 60/60 twin pairs to 2000, 81 pairs to 3000]`".
7. Sharing conserves survivors (L146-150): "survivors per period are `prod(q-2)` regardless of phases." "`[exact: proved; asserted at every machine]`".
8. Column 0 always open (L154-156): "`[exact: elementary]`".
9. Antipodal columns open; `W_1(g)` even for `g >= 2` (L157-164): "`[kernel]` (`Mirror.antipode_open`, five lines, no residues; instantiated `antipode_exposed11`, `antipode_exposed29 : Exposed29 539141103` ...)".
10. Alignment law (L167-174): "**The longest run of consecutive openings of a gear set equals the long arc of its smallest gear**". "`[exact: zero failures over 103 gear sets, research/alignment.py]`".
11. Points and dominoes (L182-188): "`[exact: corollary; checked at {3,5,7}: 9 singletons, 3 dominoes, 15 points in 12 runs]`".
12. Mod-3 law `3 | F_h(y)` (L189-191): "`[exact: proved; checked against all thirteen known F_h values]`".
13. Two and three gears jointly (L195-205): "`[exact: verified for sets of one to four gears; all six pairs and all four triples from {5,7,11,13} worked in full; crossed formula verified for all 28 pairs to 29]`".
14. Lone-pair record falls, triples rise (L207-209): "**gaps grow through accumulation of gears, never through the size of one pair.**" "`[exact: all pairs and triples from {5,7,11,13}]`".
15. Crossed-coincidence address; `g = 2` unique with `b0 = 1` (L211-216): "`[exact: all 2850 pairs 5 <= q < q' <= 400, and 753,378 pairs at y = 10007, zero failures]`".
16. Corridor (L220-226): "`[kernel]` (`Corridor.exposedSet`, `exposed_iff_mem`, `endpoint_law`, `adjacency_law`, `forbidden_pairs_count = 294`, `no_chain_of_forbidden`; `TierA.carrier`, `mem_carrier_of_chain`, `no_chain_of_carrier_empty`)".
17. Completeness lemma `q <= 2n` (L228-236): status disputed between harvests, `n <= 5` versus `n <= 3` ("Both readings agree on the bound itself; they differ on how far it is claimed to have been pushed").
18. The 32-cap (L240-247): "`[kernel]` (`Corridor.exists_class_in_run`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le`, `n2_packing`)".
19. Adjacent-gap exclusion law (L248-254): "`[exact: proved; cross-checked against full-period censuses m11..m31, 1,589 populated lag-1 cells, zero in a forbidden class]`".
20. AP lemma, mod 5 (L258-262): "`[exact: proved, verified exhaustively over all (r,g) mod 5 with g invertible]`".
21. Openings AP theorem (L263-267): "`[exact: proved; full periods m13..m29, zero violations; ...]`".
22. Escape distance = 1 (L269-277, again L1374-1382): "`[exact: all 1225 pairs, plus a general argument]`".

Section 2 (adding a gear)
23. Copies and phase bijection (L287-298): "`[kernel]` (`AnchorChain.copy_phase`, `phase_bijective`, machine-free); the \"exactly 2 copies\" count `[exact: m11..m23, hr_twoclass_r30.py A, 2N hits]`".
24. Turn law (L300-304): "`[exact: verified against brute force over all sub-machines of up to three gears from 5..29 and all their open classes, zero mismatches, research/slip_algebra.py]`".
25. Class tree never extinct (L306-310): "`[exact: proved]`".
26. Hit law (L326-330): "`[kernel]` (`AnchorChain.teeth_eq_phase`, `hop_zero`); `[exact: full period of every machine {5..23}, no exception]`".
27. Chain law and chain table (L331-342): "`[kernel]`, both directions, every gear at once (`AnchorChain.chain_law`, `teeth_eq_phase`); admissible-gap list `[exact: full periods {5..23}]`".
28. Neighbour-of-a-hit (L348-351): "`[exact: full period {5..23}]`".
29. Merge law (L355-361): "`[kernel]` for the bound form (`MergeLaw.newgap_le`, `newgap_le_step`, `newgap_le_max`, `Spectrum.merged_eq`); `[exact: the ENTIRE gap histogram reproduced against direct construction at four extensions, and `F = 18, 25, 34, 43, 58, 88` at the six steps 13->17 .. 31->37]`".
30. T1 the alphabet (L366-368): one of "five statements, all kernel-checked" (L363).
31. T2 residue necessity (L369-373): "`[kernel]` (`MergeLaw.interior_gap_mod`, `floor_of_mod`, `Machine23/29/31/37.merge_alphabet`)".
32. T3 strict alternation, padded letters transparent (L374-380): "`[kernel]` (`TwoTeeth.spacing_from_lo/_hi`, `next_kill_of_lo/_hi`, `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`, `AnchorChain.no_two_up`, `no_two_down`)".
33. T4 deletion spacing (L381-387): "`[kernel]` (`TwoTeeth.kills_gap_ge`, `kill_spacing_min`); tightness `[exact: measured minima 12/12, 18/16, 18/18, 24/22]`".
34. T5 fuel-span cap (L388-391): "`[kernel]` (`TwoTeeth.fuel_span_cap`, `fuel_le`)".
35. Saturation (L400-404): "If `q - 1 > F(M)` then `F(M+q) = F_2(M)` EXACTLY." "`[exact: proved + 48 (M,q) pairs, zero violations]`".
36. Padded-link witness (L416-419): "`[exact: two verified witnesses]`".
37. Onset gate (L421-429): "`q' <= F(M)` is NECESSARY. `[kernel]` (`TierA.onset_gate`, `padding_at_most_one_below_onset`). **Sufficiency is FALSE**".
38. Padded cost per frame (L430-433): no tag ("recorded as NOT a frame conflict").
39. Padding count bound (L434-437): "`p <= F/q + 5/6`. `[kernel]` (`padding_count_le`, no axioms)"; "`padding_three_not_excluded`".
40. Shape law (L438-442): "`[exact: every prime to 4000; j = 2, 4 proved]`".
41. Adjacent equal padded links (L443-450): "`[kernel]` (`TierA.equal_padding_forbidden_classes`, `_card = 12`, `padding_shape_dichotomy` as an iff, `no_adjacent_padded_41`)".
42. Gear 3 forbids adjacent padded links for `d = 0 mod 6` (L451-455): "`[exact: proved; all probes q' < 400]`".
43. Firing (L459-465): "`[exact: derived and verified with zero violations over 13,062 sites at 19->23 and 29->31; all four `k=4` sites of machine 29 fire, at `j = 12, 30, 0, 18`]`".
44. Sparing count and sharp `s_min` threshold (L474-483): "`[exact: proposition + exhaustive at m11/m13/m17 (945/10,395/155,925 runs, j <= 7), sampled at m19/m23]`".
45. Multiplicity of a chain (L484-489): "`[exact: every maximal run of >= 2 hits at m11..m23 -- 8 / 72 / 1,088 / 11,722 / 243,816 runs]`".
46. Depth-0 dictionary-monotonicity lemma (L490-498): "`[exact: proved, three lines; arities 2,3,4 at all six exact pairs 13->17 .. 31->37, arities 5,6,7 at the small steps]`".
47. Realisability CSP (L502-513): "`[exact: proved (CRT, one line); decider `research/crt_dict.py` gated on 2,013 tuples ...; the corpus ladders `F = 7,11,18,25,34,43,58,88` and `F_2 = 11,16,25,31,39,55,68` recovered with no period]`".
48. Layer law (L522-530): "`[kernel]` (`Layer.layer_novelty`, `Layer.minFac_lt_or_eq`, `Layer.eq_mul_prime_of_minFac_eq`); `[exact: the nine layers 13->17 .. 43->47; ...]`".
49. Shadow law (L532-535): "`[kernel]` (`Gear.sq_le_of_minFac_eq`, `Gear.R_eq_zero_of_below_sq`)".

Section 3 (the record of the bigger machine)
50. Record law, phase reduction (L546-558): "`[exact: {5..7} .. {5..29} and at 31/37 (full lower periods) and 41 (a deliberate 36.9% partial sweep whose two headline answers are still exact)]`; `[kernel]` at machine 17 at BOTH ENDS (`AnchorRecord17.record_max` ...; `surv_shift`, `phase_is_machine`, `gap18_realized`, `F17_eq_18`; 17 per-phase `decide +kernel` in `AnchorRecord17Core`)".
51. Nested next-opening formula (L573-581): "`[kernel]` as a theorem abstract in the machine (`AnchorChain.hop_zero`, `hop_iter`, `hop_one`); `[exact: equal to the walk at every column on full periods {5,7} .. {5..19}]`".
52. Attainment identity, Theorem (R68) (L585-598): "**`max( F_2(M), max_{J >= 3} Q*_J(M ; legal for q') ) = F(M + q')`, exactly.**" "`[exact: proved both ways (r22 Kleene identity; r26 standalone CRT proof); computed exactly at eight steps m11..m37 (`qstar.py`), two out-of-scan confirmations `Q*_max(43;47) = 118 = F(47)` and `Q*_max(47;53) = 145 = F(53)`, and the same vehicle then computed `F(59) = 161` ...]`; and `[exact: 27,570 tooth-counterfactual machines, zero exceptions]`".
53. Exact record algorithm (L609-613): "`[exact: six steps, 18, 25, 34, 43, 58, 88]`".
54. Word-indexed identity (L614-620): "`[exact: 6/6 steps; binding words (4), (6), (13), (8,15), (10), (10)]`".
55. Transfer to any even gap (L622-629): "`[exact: 14 of 14 configurations (d = 2,4,6,10,12,30; machines {3,5,7,11} .. {3..17}; q' = 13,17,19; all CRT phases), identity exact, 0 soundness violations, 0 firing misses]`".
56. Compatibility and corridor never interact (L631-632): "`[exact: holds because q' > 7]`".
57. Deletion ladder (L636-646): "`[exact: proved; asserted at all 32 (M,j) pairs where both sides are known exactly, one equality (`F_2(17) = 25 = F(19)`), tightest non-equality `F_2(37) = 90` against `F(41) = 91`]`".
58. Lap-phase transfer (L654-661): "`[exact: proved (CRT) + two-sided anchors ...]`".
59. R89 (L668-677): "`Q*_J(M; q') > -inf` **iff** `L(M) >= J - 2`." "`[kernel]` over an abstract opening enumeration (`WordLegal.chain_iff_word`, `word_of_window`, `window_of_word`, `qstar_iff_word`, `jmax`, `akill`), with one named hypothesis (periodicity of the gap residues), instantiated at m11/m13/m17 (`L = 1` at each); `[exact: 16/16 ...]`"; corpus row "`L = 1,1,1,2,1,3,3,2,2,2,4,3` at m11..m53. `[measured: m11..m53]`".
60. `D_g = A_kill` (L682-689): "`[exact: identity by argument; 7 for 7 by two vehicles built four rounds apart in different languages]`".
61. Same-tooth lemma (R90) (L691-697): "`[kernel]` (`WordLegal.same_tooth`, `same_tooth_window`, `literal_even_span`, hypothesis `2c != 0` discharged from `6c = 1`); `[exact: 38 realised legal words, 0 violations]`".
62. `F_j` spectra (L701-705): "`[exact: full period m13..m31; m37/m41 rows are prefix LOWER bounds]`".
63. `Q_j` margins (L706-715): "`+4, +10, +9, +10, +13, +3` at 11->13 .. 29->31. `[exact: full period m11..m31]`".
64. `Q*_J` (L716-723): "`Q*_J <= Q_J` pointwise and `max_J Q*_J = F(M+q')` exactly." "`[exact: two-sided anchors 88 = F(37) at 31->37 and 58 = F(31) at 29->31]`".
65. Spectrum-plus-depth certificate (L724-735): "`[exact: proved; table verified at ten steps]`".
66. Peel bound, Theorem D (L736-744): "`[exact: proved, hypothesis-free]`".
67. Middle-sum lemma, Theorem A (L745-753): carries "`[CORRECTION 2026-09-05, docs/proofs/16: the envelope form silently assumes the MEASURED Delta_J <= s_min; what T1-T3 prove is Phi_J <= Q*_J - m_min(J) <= F(M+q') - m_min(J)]`".
68. `Delta_J` and par trading (L754-765): "`[measured: 13 cells, exact per cell, three independent vehicles; NOT proved; at m41 two cells are bounds ...]`"; "`[exact: identity proved, decomposition asserted 30/30]`"; "`|eps| <= s_min` is `[measured: 14/14 literal cells]` and **REFUTED at 10 of 16 padded cells**".
69. Palindrome dichotomy (L766-770): "`[measured: exhaustive per cell]`".
70. The `F_3` wall (L771-781): "`[exact: script-verified and gated, f3_middles_r30.py]`".
71. Spectrum bound on `L` (L784-799): "**`L(M) <= 2 F(M+q')/q' + 1`.**" "`[exact: PROVED, unconditional given R68 and T3; verified at 12 corpus machines (173 gates) and 165,584 counterfactual machines with ZERO violations ...]`".
72. Bare-word uniform cap (L800-811): "`[kernel]` (`BareAlt.bareAlt_inadmissible_iff`, `no_gapWord`, `no_bare_run`, `no_bare_run_ge`, `S_card = 28`, `psord_le_five`, `psord_ne_four`, `psord_eq_one_iff/_two_iff/_five_iff`, `fitsB_of_open`, `open_of_gapWord`, `inadmissible_iff_capC`), instantiated at m23/m37/m41/m43".
73. Literal cap (L812-823): "`[kernel]` both ways (`LiteralCap.no_run_seven`, `s_eq`, `literal_chain_le_six`, `cap_six_classes_sharp`; `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `no_cap_five`, `cap_spectrum_counts`), verified against every prime `<= 5000`, 0 mismatches."
74. Polignac cap (L824-830): "`[kernel]` (`PolignacCap.cap_gcd_*`, `capOf_le_twelve`, no axioms at all; each cap checked sharp)".
75. `L = max(L_bare, L_pad)` (L831-838): "`[measured: m11..m53; L_pad(47) = 3 measured ...; L_pad(53) = 3 DERIVED ...]`".
76. EXPCAP (L839-843): "`[exact: proved; asserted numerically at every (M,m) cell m11..m53]`".
77. Killer profile (L844-858): "`[measured: exact CRT decisions at m19..m41; 0 realised, 0 undecided at the full machine; ...]`".
78. `L` as a density statistic (L859-868): "`[measured: exact censuses and exact CRT decisions]`".
79. Exact null for `L` (L869-879): "`[exact: two independent routes agreeing to three decimals; m41..m47 rows labelled PROXY]`".
80. Kleene identity (L883-888): "`[exact: verified at m11..m29; the identity itself is not kernel-checked]`".
81. The potential (L889-899): "`[kernel]` for the certificate direction (`Potential.IsPotential`, `chain_le_potential`, `D_of_potential`, `merged_le_of_potential`; `Potential19`, `PotentialLadder`)".
82. Survivor generator (L900-913): "`[exact: proved for every j; verified exact, full period, seam-stitched at every scannable step ...]`; `[kernel]` at 11->13 (`Gen11.gen_zero = 11`, `gen_one = 16`, `Gen11Sound.generator_sound` ..., independence gated by `DepAudit.lean`)".
83. Increment law (L916-938): "`[kernel]` at all six LITERAL steps, both halves, hypothesis-free (`Increment.increment_law_literal_steps`, 1,749 jobs; ...; `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`). It is NOT kernel-checked as a general statement"; "`[measured: 11 of 12 testable corpus steps, failing only at the padded 31->37 by +8]`".
84. Triple inequality and `Delta_3` (L942-949): "`[exact: the reduction proved; the table verified, literal middles separated from padded]`".
85. Anchor line's own increment row (L950-959): "`[exact: full period, eight rungs]`".
86. Lower side forced (L963-966): "`F(M+q') >= F_2(M)` with no computation". "`[exact: every rung {5}+7 .. {5..23}+29]`".
87. What the new gear must do; decompositions (L967-975): "`[exact: every computable rung]`".
88. Shape of the extremal stretch (L976-981): "`[exact: 132 maximisers, full period]`".
89. Record gaps are isolated (L982-989): "`[exact: full period, seven machines]`".
90. Ordinary at the bottom, made at the top (L990-1000): "`[exact: full period {5..11} .. {5..23}]`".
91. Record genealogy (L1001-1011): "`[exact: computed by residue arithmetic on the column, no scan; every record column re-verified at its own machine]`".
92. When the record is scan-free (L1012-1019): "`[exact: consequence of R68 plus the counted census; named, not built]`".
93. The involution (L1023-1026): "`[kernel]` (`Mirror.mirror_gear`, instantiated at m11 and m29)".
94. Full symmetry group is `Z/2` (L1027-1035): "`[exact: proved + brute-forced over all 92,400 affine maps at m11 and all `2P` rotations and reflections at m11/m13]`".
95. Self-mirror stretch located (L1036-1044): "`[exact: proved; verified against exact full-period `W_j` censuses at m11..m29 for every `j <= 12` ...]`; the counting half `[kernel]` (`Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one`, `self_mirror_unique`), instantiated only at m11."
96. Self-mirror stretch never word-legal at depth `>= 3` (L1045-1052): "`[exact: proved; gated at m11..m23, J = 2..7, 185 assertions]`".
97. Mirror on records / transfer coordinates (L1053-1061): "`[exact: proved + verified on all 24 exact record stretches on file (150 gates) ...; kernel-checked as `CrtSlots.mirror_59`]`".
98. Word reversal (L1062-1071): "`[exact: proved; gated on the exact 4-tuple dictionaries at m23/29/31/37 ... and on two CRT transfer supersets ...]`".
99. `F_2 >= 2 d_0` and `d_0` closed form (L1072-1077): "`[exact: theorem + closed form; gated at 15,217 counterfactual machines]`".

Section 4 (inside the window)
100. Window identity (L1084-1091): "`[kernel]` (`Horizon.exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt` with the strict bound `p < y`; `BlockedSlots.survivor_iff_twin`, `twins_infinite_iff_survivor_in_window`); `[exact: ... `survivors(y,K) = T(6K+1) - T(y)`, verified at `y = 11..1009`]`".
101. Square gate (L1095-1099): "`[exact: minimal certifying sets verified y = 13..59]`".
102. Whole-window statement (L1105-1110): "`F(q) < W(q) - q/6` forces an opening in the window"; "Measured `F/W = 0.25` flat from `q = 5` to 53"; "`[measured: the ratio, q = 5..59]`; `[exact: the implication is arithmetic]`; the budget inequality holds at every computable rung through 59 (203 against budget 204 at 53->59)."
103. Adjacent-frame conditional theorem (L1112-1117): "`F(2,y) <= 354 + alpha(S(y) - 328)`, checked at every prime in `[53, 10^6]`, zero failures ...; beyond `10^6` by Rosser-Schoenfeld." "`[exact: conditional theorem, checked to 10^6]`".
104. Where the worst stretches sit (L1124-1134): "`[exact: full-period computation, research/anchor235/period_vs_window.py]`"; "`[measured: to q = 5000; mirror pairing exact at every machine]`".
105. Three "how short" statistics (L1136-1146): 0.663; 0.684; `q^0.51` against `2q ln q` (worst 0.544).
106. Every section holds a twin (L1150-1159): "`[measured: 667 sections to q' = 5003]`"; "observed/predicted 1.0028 over `1000 <= q' <= 5003`".
107. Inside the section the machine below is exact (L1167-1174): "`[exact: forced]`; `[measured: 667 sections to q' = 5003 -- gear `p` is the death rung of at most 3 columns in its section, and of NONE at 77% of sections with q' >= 500]`".
108. Section's blocked word is the divisibility lattice (L1176-1183): "`[measured: gated over 666 sections, with the per-gear bands contiguous]`".
109. Residue vectors uniform (L1187-1195): "`[measured: 667 sections, twin_provenance_r29.py, 8/10 gates]`".
110. Provenance (L1196-1203): "`[measured: 130,664 new twins over 667 sections]`".
111. Blocked-run assembly (L1204-1212): "`[measured: 667 sections, exploratory, not pre-registered]`".
112. Walk from `q^2` (L1216-1229): "`[exact: research/anchor235/slot_walk.py; all landings verified twins]`"; "**every landing is a twin prime pair** ... `[exact: 667 primes]`".
113. Onset law (L1237-1243): "`L0(y) <= L* = 27129` for every `y`, unconditionally (via Montgomery-Vaughan ...). `[exact: unconditional theorem of the programme]`".
114. First double column `k = 20` (L1244-1245): "`[exact]`".
115. Whole anchor cycles (L1246-1253): "`[exact: below 10^8, 156 such cycles, all on the rule]`".

Sections 5-7
116. Holds on every tooth-moved machine (L1267-1276): record law "`[exact: 27,570 members]`"; spectrum bound on `L` "at every one of 165,584 counterfactual rows, zero violations".
117. Does not hold on the family (L1280-1306): budget inequality "fails at 0.00-0.56% of members. `[exact: exhaustive m11..m19]`"; increment law "13.3 / 13.9 / 14.5 / 21.7 / 22.3 per cent" "`[exact: exhaustive m11..m19 and the full 142,560-member 19->23 family]`"; max `L` "`[exact: exhaustive at five steps, 165,584 rows]`"; residual violators "`[exact: pinned family, three steps]`"; depth-2 "`[exact: gated at 15,217 old machines]`".
118. Gears 5 and 7 through the bare alternation (L1310-1326): "`[exact: exhaustive on the family]` The necessity direction is `[kernel]` (`BareAlt.no_gapWord`)."
119. Twin machine a low-`F` outlier (L1330-1339): "`[exact: exhaustive m7..m23, pinned at m23; the rows are NESTED, so no p-value is claimed]`".
120. Section-view counterfactual (L1343-1355): "`[measured: 667 sections; a pre-registered prediction REFUTED -- the section CAN tell real teeth from moved ones]`".
121. CORRCAP (L1386-1397): "`4, 2, 3, 5, 25, 25, 11, 5` at 19->23 .. 47->53 and **INFINITE from 53 -> 59 on**". "`[exact: explicit automaton on the 35 x 3 corridor states with cycle detection, GATE B5 r31; R75's row reproduced 9/9]`".
122. No fixed-depth counter can bound `L` (L1401-1410): "`[exact: proved for fixed-depth truncations given the measured EXPCAP growth]` \"No counter of any kind\" is labelled JUDGMENT, NOT RESULT."
123. Pairwise convexity stops at m19 (L1414-1423): "`[exact: soundness proved; every claimed bound carries an exact rational dual verified in integer arithmetic; the m19 SDP verdicts are numerical and flagged]`".
124. Congruence-class potentials certify nothing (L1424-1426): argument given, no tag.
125. L1 character bound blind to the teeth (L1429-1431): "provably BLIND to the teeth: `sum_m |Shat(m)|/P = prod_q S_q/q` does not depend on `v_q`".
126. The 2F wall (L1445-1450): "`[measured: the row; the wall itself is a theorem about what cannot supply it]`".
127. `COV(M)` (L1459-1470): "`[BUILT in round 20: research/cov_sat.py, mechanic.md K1 - exact spectra with complete hole lists at m11..m37, m41 complete; the harvest's NOT BUILT tag was stale. Round 32: research/cov_sat_r32.py adds F(61) >= 171, F(67) >= 175, F(71) >= 185 as verified lower bounds; UNSAT cost grows 6-11x per rung, so no upper bound past m41.]`".
128. Multi-lag exposure bound and renewal ladder (L1471-1484): "`[rigorous inequality; the factor is NAMED and NOT BUILT]`"; ladder "built and rigorous".
129. Jacobsthal-square condition (L1519-1524): "true at 8 of the 13 corpus steps, failing only at the five small ones."

### c. UNEXPLAINED REGULARITIES (zero or few exceptions, no mechanism given in the document)

1. L207-208: "The record of a lone **pair** falls as the pair grows (5 at 5x7, 4 at 5x11 and 7x11, 3 at 11x13) while triples give 7, 7, 6, 6".
2. L245-246: 32-cap "Escalation-checked: adding gears does not lower it through gear 23."
3. L266-267: "the longest run of equal consecutive gaps is 3-4 at every machine, with `g = 5` exactly every time".
4. L339-346: chain-table depths `2, 1, 2, 2, 2, 3` at layers 7..23; "**the depth is not an algebraic consequence.**"
5. L390-391: T5 "Saturated only at 11->13 and 19->23; one below elsewhere."
6. L440: shape `j = 3` "4% of abstract pairs but 0 of 546 actual primes `11..4000`".
7. L477-479: "the smallest span at which two points of one run are hit in the same copy is `4, 6, 6, 8, 10` at m11..m23 -- exactly the smallest realised legal letter each time."
8. L528-529: "seven of nine owe nothing in-band at all, the exceptions being 221 = 13x17 beside prime 223, and 437 = 19x23 beside prime 439".
9. L649-650: "`F(M+q') - F_2(M)` is 3 at 29->31, 1 at 37->41, 0 at 41->43."
10. L677: "`L = 1,1,1,2,1,3,3,2,2,2,4,3` at m11..m53" (non-monotone; L2015-2016).
11. L708-709: `Q_j` margins "`+4, +10, +9, +10, +13, +3`"; L711-713 "the word-free margin collapses from `~0.45q'` to `0.10-0.11q'` at machines 29 and 31, while the word-restricted margin does not".
12. L741-742: triples with both flanks above `s_min` "measured 0, 0, 16, 4, 24, 131, 205, 317 at m11..m37".
13. L751-752: "measured `Phi_J <= F_2 - b` at every non-empty literal even-`J` cell, margins +5 (m19), +10 (m29), +9 (m31)."
14. L754-758: "every LITERAL cell lies in `[-3, +4]` at m11..m41, and the excess SHRINKS with depth (`Delta_5 = 0` exactly at both machines where `J = 5` exists); confirmed out of sample at machine 53"; "NOT proved".
15. L763-765: "`|eps| <= s_min` is `[measured: 14/14 literal cells]`"; "`max |eps| = 4` along maximising chains over 12 cells against `s_min` running 4..14."
16. L766-770: palindrome dichotomy: "At every measured cell the maximising word is unique up to reversal"; at `J = 5` "unique and SELF-REVERSE".
17. L773-774: "At every other machine m11..m37 the `F_3` maximiser's middle is not a legal letter of any class."
18. L792-793: (PARITY) "TIGHT at m11, m13, m29" (and L2026-2027 "at 13-88% of counterfactual rows").
19. L833, L836-838: "`L_pad = 0,0,0,1,1,1,2,2,2,2,3,3` ... it takes every value 0..3 and it GROWS"; "The four machines where `L > L_bare` (m37, m41, m43, m53) are exactly the `S`-machines whose record is carried by a word containing the padded letter `q'`."
20. L840-843: EXPCAP row "`1,1,1,4,2,3,5,18,13,10,5,21`"; "`EXPCAP - L` is NOT bounded (16, 11, 8, 18 ...)".
21. L846-851: killer profile "BIMODAL and EMPTY IN THE MIDDLE"; "**No extension at any machine was attributed to the open constraint of a gear above 7.**"
22. L861-865: independent-letter model "predicts the longest legal run to WITHIN ONE UNIT at every scanned machine"; "The free screens ... are exactly ONE LENGTH too generous at 7 of 8 next-prime cells."
23. L866-868: "the next prime is USUALLY but not always the maximising gear (m23: `L_31 = 2 > L_29 = 1`; m37: `L_53 = 3 > L_41 = 2`)".
24. L873-874, L877-879: "Alternation costs a uniform 12-14%; dependence between consecutive gaps is a factor 0.43-1.00, NOT monotone in the machine"; "at m19 the order-1 null moves only 3% of the way, so the dependence that limits `L` there is beyond lag 1."
25. L895-897: potential "tail depths NOT growing with the machine (4, 3, 5, 4); `(C2)` holds with EQUALITY in every branch at every machine and its deepest branch is always that machine's own `no_big_run`."
26. L926-929: increment law "`[measured: 11 of 12 testable corpus steps, failing only at the padded 31->37 by +8]`; confirmed OUT OF SAMPLE at 53->59".
27. L944-946: "`Delta_3 = -3, 2, 0, 2, 4, 3, 2, 0` -- **bounded by a constant while `s_min` grows linearly**".
28. L947-949: "The literal triple inequality holds at EVERY step including 31->37 (70 <= 80)".
29. L953-954: "`F' - F_2 = 1,0,0,2,0,3,4` against `s_min = 2,4,4,6,6,8,10`".
30. L976-979: "Of the 132 stretches attaining `F_j` at m19/m23/m29 ..., ZERO are literal and ZERO are qualifying: the attaining shape is always two near-maximal flanks with the machine's SMALLEST gaps interior (2,3,4,5,7)".
31. L982-988: "The neighbours of every record gap are small"; "**No explanation is on record for why a record-size gap of a CRT word has only small neighbours**".
32. L985-986: "`F_2(47) = 134` is attained at `[54,80]`, containing NEITHER a maximal gap."
33. L990-1000: "the record is MADE at the top three or four layers, where each gear removes 2-3 survivors a random stretch would keep"; "The three longest gaps of every machine share the profile to within one survivor"; "The top layer carries 1 to 3 survivors, ALL on the top gear's teeth".
34. L1003-1005: "The ancestor is ALMOST NEVER the `F_J(M)` maximiser (1 of 8) -- it is a RUNNER-UP, by 2 to 14 -- but its largest gap is itself a merged run one level down (7 of 8) ... For the `F_J` records the largest gap is merged one machine down in 12 of 12."
35. L1019: "Winners get shallower as machines grow: `k_win = 3` at 31->37 and 37->41, `k_win = 1` at m41."
36. L1106: "Measured `F/W = 0.25` flat from `q = 5` to 53".
37. L1109-1110: "the budget inequality holds at every computable rung through 59 (203 against budget 204 at 53->59)."
38. L1116-1117: "the observed maximum is `2.432 q` at gear 37."
39. L1131-1134: "the worst runs sit DEEP in the period, in mirror pairs ... **never at the window**. The run the pattern happens to have AT `q'^2/6` is short." `[measured: to q = 5000 ...]`
40. L1139-1146: the three shortness figures (0.663 worst at `q' = 137`; 0.684 at 29->31 falling by band; "grows like `q^0.51` while the section grows like `2q ln q`").
41. L1150-1154: "Every section holds a twin"; minima "rising **2, 6, 10, 21, 51**" / "**2, 3, 6, 7, 19, 21, 42, 51, 68**".
42. L1157-1158: "Aligned count per section `= anchor-open x prod_{7 <= g <= q}(1 - 2/g) x 0.66-1.0`"; "observed/predicted 1.0028".
43. L1172-1173: "gear `p` is the death rung of at most 3 columns in its section, and of NONE at 77% of sections with q' >= 500".
44. L1187-1190: residue classes of new twins "uniform over the tooth-avoiding classes to total variation 0.0026 (mod 5), 0.0033 (mod 35 ...) and 0.0097 (mod 385 ...)".
45. L1196-1203: "The two sides of a new twin are INDEPENDENT"; "grows like the RECORDS of an iid Mertens sequence: 2.2 at `q' < 100`, 3.7 at `q' ~ 5000`"; "a gear `> p/2` about HALF the time (46-48% ...)"; "`q'` itself appears in NO provenance."
46. L1204-1212: "single-kill levels are 58-63% of the depth and the top single-kill chain 46-48%, in every band"; "the top five levels are single-kill in 100% of trees"; "60% of merges are EXTENSIONS and 40% JOINS in every band, the median join ratio is exactly 1/2"; "the top of the tree is UNBALANCED (... ~1:3)".
47. L1224-1229: "**every landing is a twin prime pair**; walk length median 19, maximum 265 at `q = 4637`"; "the position of an open whole cycle inside a section is uniform (quartiles 0.24, 0.48, 0.74)."
48. L1240-1242: "max `L0 = 17` (at `y = 13`), `L0 = 0` in 153/442 ..., and the first double sits at column ~2-4 with no growth in `y`."
49. L1249-1251: whole cycles "1226 sections, 1088 with no open cycle, 121 with one, 16 with two, 1 with three; ... longest dry stretch 50 sections".
50. L1303-1304: "Excluding wrap-pair members the minimum slack is 8/6/6/5/4/9, positive at every step."
51. L1312-1315: "**0 of 4 / 605 / 19,408 / 1,340 bare-letter `L >= 3` words inadmissible** (0 exceptions in 21,357 rows)" (necessity direction kernel; the observation "with one exception class (the shifted letter `a + q'`), not a theorem", L1323).
52. L1320-1322, L1326: "all 22 pinned `L = 3` rows have `v_5 = 2`"; "every old gear above 7 explains under 1% at every step"; "the SMALLEST letter gives the SHORTEST words."
53. L1330-1334: twin machine "at the 20.0 / 18.1 / 26.4 / 17.1 / 11.9 percentile ... never the minimum"; "STRENGTHENS WITH DEPTH"; mechanism "OPEN with three candidates dead" (L1339).
54. L1344-1345: "all moved positions agree with each other -- **the real class is the odd one out.**" (mechanism offered for the sign only, L1355).
55. L1380-1382: "`MF_3 mod 35`, `MF_3 mod 385` and `MF_4 mod 35` are identical at every step".
56. L1402-1405: "**`S^(2)_m = S^(4)_m = S_m` at all 21 measured cells (m19..m37)**"; "`min E_0/N` ... growing in both `m` and `M`".
57. L1445: "`S_2 = F + q' - F_2`, measured 9..49 and growing roughly with `q'`."
58. L1453-1454: "every `U <= 74` certifies, `U in [75,85]` stalls at `U`, `U >= 86` stalls at 86".
59. L1474-1475: exposure bound "Measured SHORT by a factor 2-29."
60. L1619-1620: legal alphabet "growing 1,2,2,3,3,3,4,5,6."
61. L1652-1653: "`A_4` (three gap values, phase-free, 14,368 states) is EXACT at all seven scannable steps."
62. L1711-1716: "padding switches on and off with `q' mod 35`"; padding share "erratic and non-monotone, off the exponential by 20-1000x".
63. L1723-1725: gap-value law "multiplicative and arithmetic, with a three-line closed form (`c_5 c_7`), accounting for about a quarter of what was called noise."
64. L1739-1740: holes: "the tightest is 0.7059 at m23, so `> 0.70 F` holds".
65. L1756: flank envelope "holds WITHIN every step (19/19); the envelope follows OCCURRENCE COUNT, not span."
66. L1776-1778: "the exact loss rule `loss = sum phi(hole+1)`".
67. L1781-1783: "a monotone DOWNWARD ladder `129.776 -> 125.659` at m13..m37."
68. L1800-1801: "the inflation onset is at span 68, sharply (every reverse class of span `<= 67` realised, first refutation at 68)."
69. L1998-2000: classes `gcd(e,105) = 15` and `105` "have the SMALLEST increments of all `d` tested (max 0.632 and 0.483 against 1.235 for twins)."
70. L2029-2030: "`A_relax` is non-monotone (`1,2,2,3,2,3,4,2,2` at m11..m41)".
71. L2047-2048: `Ghat` "mean-field part is closed form and carries 69-77% of the energy".
72. L2059-2063: "Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?" ... "No teeth-arithmetic separator of the three open `Phi` rows was found".
73. L2069-2071: "`spearman(L, n_0) = +0.311` beats both `a_min` and `min(n_a, n_b)`, and `n_0` does not depend on `v_{q'}` at all"; "UNCLAIMED."
74. L2072-2076: "the richest classes are `+-s` of the SMALL gears ... and this is NOT the naive endpoint-survival prediction (`v = 2 mod 5` at 1.70 beats `v = 0` at 1.16). UNEXPLAINED."
75. L2086-2087: "the multiplicity residue (`onset/Y_5`, a near-constant factor 1.37-1.41) is the only part still unexplained."
76. L2113-2114: "the tier-C residual GROWS (4 at `y=13` to 96 at `y=23`)."
77. L428-429: "at `q' = F(M)` exactly the supply is 2, precisely the number of maximal gaps in the period."

### d. OWNER'S WORDS

No sentence of the human is quoted in this document. One mention of a human instruction:

1. L2201-2205: "**No matrix or transfer-matrix formulation of the machine exists** anywhere in the archive or the early design documents. The nearest objects are the single-cycle walk reduction ... and the transfer-matrix route over the gap word, which is recorded as REFUTED in both its forms. The matrix frame first appears as a HUMAN DIRECTIVE for round 20." The directive's wording is not given. Follow-through: the document does not say under that name what was done with it. (Objects in the document with matrix form, not tied to the directive by the text: the T3 "alternation transfer matrix", L860-861; the Kleene max-plus identity `F(M+q') = L (x) K* (x) R`, L883-888, "r22 Kleene identity", L594; the eigenvalue claim of "Round-22", L1776-1778.)

Text that reads as a standing rule but is not attributed to anyone:
- L43-48: "It is the **target**. It is accepted as true here; the project is not entertaining that it is false. It is never called a law, and nothing measured in this document is called a law."
- L1865-1866: "**\"The real machine grows, untouched happens exactly once\"** -- WITHDRAWN as overstepping the line of enquiry. (`anchor-235.md` 10.)"

Predictions and pre-registrations on record, attributed by the document to lanes or to "pre-registration", not to the human: L778-779 ("Prediction on record: `F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` have non-legal middles" -- no outcome stated); L927 ("predicted `F(59) <= 179`, measured `<= 178`, now `= 161`"); L1349-1350 and L1859-1862 (section pre-registration C, refuted); L1580-1583 (alternation-pair predictor, refuted by its own pre-registered test); L1802-1805 (three pre-registered closed forms for the onset, all fail); L1848-1858 (S4, "1 to 3", V4, refuted); L1995-1997 (harvester's own prediction, refuted).

Agent quotations carried in the text (not the owner): L315-318 (`class-tree.md`), L413, L530, L624-625, L1704, L1722 ("Don't hunt one."), L1793 ("I had built a frontier out of a symptom."), L1882 ("Do not build bounds on 13."), L1895 ("The third overclaim in this area."), L1926-1927 ("A scaling judgement made without building the thing cost a working route for most of the programme."), L2016-2018, L2039-2040 ("I did not build it."), L2054-2055, L2173-2174, L2191-2192.

### e. CLOSINGS

Classes: (i) refuting instance in the repo's own data; (ii) proved impossible inside the repo; (iii)
closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the text gives a
reason that is none of these, the reason is quoted and no class is forced.

Sections 0-7 (closings stated in the running text)

1. L110-112, (i): "the two other \"observed tooth patterns\" -- alternation of low/high on successive gears, and tooth differences running 3,5,7,9,... -- BREAK at prime gaps of 6 (23->29, 31->37); only the `u'` identity survives."
2. L146-150, (ii) with count wording: "tooth-sharing **counts** gain only `O(T(y))` per window, and over full periods sharing changes nothing at all ... Sharing moves WHERE the waste lands, never HOW MANY survive. `[exact: proved; asserted at every machine]`".
3. L155-156, reason given, no instance: "Its uselessness is on record: column 0 is a primorial multiple, i.e. as far from the window as a column can be."
4. L176-178, (iii): "its limitation is exactly the open problem: **the law says SOMEWHERE IN THE PERIOD**, and the period is the primorial while the certification window is the first `~y^2/6` columns."
5. L187-188, (iii): "What it says nothing about is the spacing BETWEEN the objects, which is the whole problem."
6. L253-254, (i): "Scope: ADJACENT gaps only; at separation `j >= 2` the same classes carry up to 35.8M counts."
7. L269-277 and L1372-1382, (ii) plus (i): "**The decisive negative on corridors, on record since round 9: escape distance = 1.** ... **Corridor arithmetic constrains WHERE top-gap configurations sit, never HOW BIG they are** -- at modulus 35 and ... at ANY bounded modulus. `[exact: all 1225 pairs, plus a general argument]`"; "lifting the modulus `35 -> 385 -> 5005 -> 85085 -> 1616615` adds EXACTLY ZERO exclusions".
8. L312-318, (iii): "bounding the sideways distance to the nearest open branch inside the window is Reduction A itself. Every route in the programme is an attempt to bound the sideways step."
9. L320-322: "They do not say which of those alignments the old machine realises." (limit stated, no class)
10. L344-346, (ii), cited `proofs/AnchorChain.lean` header: "**the depth is not an algebraic consequence.** A run inside a two-class set alternates freely, so `D_g` is a fact about the lower gap SIZES -- a per-machine measurement, not a residue theorem."
11. L348-351, (i): "\"One side of a hit is open\" is not a way to find openings." (0.2342 against 0.2481 and 0.0881)
12. L393-396, (i): "the literal-only version MISSES padded links (undershoot 71 against `>= 88` at 31->37), and \"all spacings in `{0, +-2u}` without alternation\" is TOO PERMISSIVE (overshoot 45 against 43 at 23->29, on the illegal word `(10,10)`)."
13. L406-408, (i) stated as provable: "**along the consecutive chain `q'` is always the next prime and `q' < F(M)` throughout** (47 against 354), so the compliant regime and the needed regime are PROVABLY DISJOINT."
14. L410-413, (ii): "`(k-1)(q-1) <= (k-1) F(M)`, VACUOUS whenever `F(M) >= q-1` -- precisely the regime the chain lives in. \"Bounding `k` needs the ARITHMETIC of which gaps fall within 1 of a multiple of `q`.\""
15. L423-424, (i): "**Sufficiency is FALSE**: machine 29 has `F = 43 >= 41` yet `supply(29,41) = 0` exactly".
16. L436-437: "`padding_three_not_excluded` records that once `F >= (13/6) q` the budget stops excluding three padded links." (kernel-recorded limit)
17. L449-450, (i): "the round-14 padding lemma (whose spectrum threshold expires at 37->41)".
18. L467-470, (ii): "it retired a whole line of hoped-for suppression factors: realised `k`-chains per new period `= N_k` exactly. There is no surviving fraction to multiply a ceiling by".
19. L488-489, (i) with count wording: "Gated negative attached: **the multiplicity does not decrease with `k`**, so the count alone can never bound `L(M)`."
20. L515-518, (i), an earlier belief reversed: "The cost profile is the opposite of the intuition the project carried for five rounds (Constructor r28) ... **shallow queries are the dear end and deep queries the cheap end**".
21. L569-571, (i): "the reduction is CONCEPTUAL, not economic, in a slot-walk kernel encoding (86,173 kernel column tests against the direct scan's 85,085 -- 1.01x)."
22. L578-581, reason given: "exponential in layers, no cross-layer cancellation found"; "the scan form is quadratic but needs `F+1` as its term bound, which is the unknown."
23. L600-603, (iii) by wording, resting on the proved identity: "because `Q*_max` EQUALS `F(M+q')`, \"the word-legal criterion certifies the budget inequality\" is the SAME statement as \"the budget inequality holds\". **There is no slack in it to exploit.**"
24. L648-650, (ii) plus (i): "**It is logically circular as an induction step** ... its slack thins along the ladder: `F(M+q') - F_2(M)` is 3 at 29->31, 1 at 37->41, 0 at 41->43."
25. L679-680: "The reduction moves the open question, it does not close it: `L(M)` bounded is still open."
26. L713-715, (i): "the ALL-DEPTHS hypothesis-free form FAILS from 43->47 on (152 > 150; 177 > 171) with machine-verified witnesses -- which kills that form, not the budget inequality."
27. L732-735, (ii): "Circularity recorded (Constructor r29 self-correction): ... those rungs are method demonstrations, not independent bounds."
28. L742-744, by an internal label with the shortfall stated: "It does NOT reach `J >= 4`: the free reduction gives only `2F_2 - q'`, short by exactly `F_2 - a` (R55's 2F wall)."
29. L750-751, correction: "`[CORRECTION 2026-09-05, docs/proofs/16: the envelope form silently assumes the MEASURED Delta_J <= s_min ...]`".
30. L763-764, (i): "`|eps| <= s_min` is `[measured: 14/14 literal cells]` and **REFUTED at 10 of 16 padded cells**".
31. L776-778, (iii) with (iv) wording: "The recurrence is a residue event with base rate `3/q'`, so it WILL recur; it is labelled arithmetic luck per step, never a law."
32. L784 and L794-795, (ii): "(the theorem that retired requirement (B) as posed)"; "The consequence is that `L` is `O(F/q')`, not `O(1)`, and `F/q'` is measured `0.54 .. 2.64` and growing."
33. L819-823, (i): "Scope: LITERAL chains only -- padded runs escape it, \"killed runs are bounded by 6\" is FALSE, and it is NOT a density fact ... It also never predicts realised arity: litcap 4 at m41 where the literal 2-word count is exactly 0; litcap 2 at m37 where `A_kill = 3` (forced padded)."
34. L842-843, (i): "`EXPCAP - L` is NOT bounded (16, 11, 8, 18 at m37/m41/m43/m53): the exposure half over-caps by an arithmetic-selected amount."
35. L876-877, (i): "the \"18 against 4\" gap at m47 is mostly the estimate, not the machine."
36. L886-888: "**the identity names no truncation depth**".
37. L897-899: "The CONVERSE is not formalised, and a potential valid at every machine at once is not known: the generator is arity-free but NOT machine-free."
38. L925-927, L931-934, (i): "It is NOT kernel-checked as a general statement"; "failing only at the padded 31->37 by +8"; "the induction step is not, and the LP vehicle cannot supply it (cost is a primorial in the number of held gears)"; "the increment width asks for something FALSE since `F(37) = 88 > 80`."
39. L936-938, (i): "13-22% of the tooth-counterfactual family violate it ..., so no proof from \"same gears, same density, symmetric teeth\" can exist."
40. L973-975, (ii): "**Parity is not a constraint** -- old gaps are mixed parity and `q'` is odd, so any gap parity has a tooth arrangement; the obstacle is arithmetic mod `q'`, never parity."
41. L976-981, (i): "**The shape of the extremal stretch is the wrong shape to qualify.**"
42. L986-989, (iii) plus (i): "**No explanation is on record for why a record-size gap of a CRT word has only small neighbours** -- it is named as \"the part with no teeth in it at all\". And the isolation does NOT explain `F_2`: at m29 `F_2 = 55` comes from `(30,25)`".
43. L1000: "What repeats from rung to rung is the SHAPE, not the pattern." (stated, no class)
44. L1009-1011, (i): "The ancestor's RANK among `M`'s own `J`-runs by span is 8 to 219, so `F(M+q')` cannot be computed from the top-`k` `J`-runs of `M`, nor from `M`'s spectrum records."
45. L1033-1035, (ii): "**Any parity lever from a symmetry of the opening set is worth EXACTLY ONE UNIT, a factor of two, never four; there is no mod-4 version to hope for.**"
46. L1060-1061, no reason given, (v): "No inequality on `Q*_J` or `F_J` follows."
47. L1100-1101, (i): "Beyond the horizon openness is NOT twinhood: nudge home 595 of the `{5,7,11,13}` machine is `(3569,3571)` with `3569 = 43 x 83`."
48. L1119-1120: "**This is the whole open part.** Everything else in this section is positional information that the whole-window statement does not need."
49. L1157-1159, (iii)/(iv): "Twin counts are Hardy-Littlewood: observed/predicted 1.0028 ... The section is a Mertens word at every scale, with sections differing from one another only by scale."
50. L1161-1163, (iii): "Recorded overstatement, corrected: \"every section holds an aligned column\" is STRONGER than the twin conjecture -- a dead section would be a twin gap `>= 4 sqrt(x)`. And nothing here is provable by the machine: twin gaps are unbounded in principle and the `ln^2` scale is heuristic."
51. L1181-1183, (iii): "Recorded negative from the same run: **no section-specific feature of gear interactions was found** -- both which vectors survive and where the strikes come from reduce to CRT and to the smaller machines' open words."
52. L1190-1191, (iii)/(iv): "**The enabling alignment is the CRT product, nothing finer**: there is no preferred combination and no gear whose position in its own word makes a new twin more or less likely."
53. L1211-1212, (iv): "Nothing repeats at the tuple level (no top 3-tuple pattern reaches 3% of sections); only the statistics are universal."
54. L1231-1233, (iii): "Existence for a FIXED gear set is CRT (`prod(q-2) x 3/5` open columns per period, never zero); for the GROWING gear set it is the conjecture. The walk is closed by a recursion of depth `pi(q)` and no formula collapsing the recursion has been found."
55. L1242-1243, (i): "Scope: 310 of 442 real windows have NO twin in the onset prefix, so the onset scale is not itself a contradiction."
56. L1251-1253, (iii): "The section is NOT the natural unit for whole cycles, and existence for the growing gear set is the Hardy-Littlewood sextuplet conjecture -- stronger than twin primes."
57. L1286-1287, (i): "no argument using only \"same gears, same density, symmetric teeth\" can prove the increment law."
58. L1288-1293, (i): "**Any proof that `L` is bounded must use the teeth.**" (the `L = 5` member, L1289-1291)
59. L1294-1299, (i): "**The residual violators are not a congruence on `F(M)`.**"
60. L1322-1324: "This is an OBSERVATION with one exception class (the shifted letter `a + q'`), not a theorem".
61. L1337-1339, (i): "Honest negatives attached: the BUDGET SLACK ... is UNDISTINGUISHED (59.0 / 37.2 / 49.3 percentile ...); the real machine's depth-2 slack is ORDINARY (23.7-86.5 percentile); and the MECHANISM of the outlier is OPEN with three candidates dead (section 8)."
62. L1349-1350, (i): "a pre-registered prediction REFUTED -- the section CAN tell real teeth from moved ones".
63. L1384-1393, (ii): "**INFINITE from 53 -> 59 on** ... **no fixed set of small gears can ever cap the alignment order again.**"
64. L1399-1410, (ii) with (iv) wording: "fixed-depth Bonferroni kills NOTHING"; "`E_0(w) = prod_g c_g(X)` is a `P`-scale count of columns ..."; "`[exact: proved for fixed-depth truncations given the measured EXPCAP growth]` \"No counter of any kind\" is labelled JUDGMENT, NOT RESULT."
65. L1414-1423, (i): pairwise convexity, "`L* = 27` against `F(19) = 25`"; "no pairwise-consistent reasoning, linear or semidefinite, suffices"; "fail along the SAME axis -- arity, not convexity."
66. L1424-1426, (ii): "**Congruence-class potentials certify nothing at any modulus** ... forces `0 >= m`, because every class mod `m` contains a blocked column."
67. L1427-1431, (i) and (ii): "margins 67.6 .. 4.3e10 and GROWING"; "The L1 character bound is provably BLIND to the teeth".
68. L1432-1441, (i) with (iv) wording: "A counting bound needs `mult` to exceed `2 sum 1/q ~ 2 log log y` while measured `mult ~ 2` ... **the capacity bound is close to achievable and its failure is not slack.**"; overlap counting "vacuous from `y = 37`"; local capacity cap "dies two to three gears above ANY base".
69. L1443-1450, (ii): "since every unitary invariant of the machine is a function of the gap histogram, that is a THEOREM that the invariant route dies. **No instrument on record supplies `S_2`.**"
70. L1452-1455, (i): "\"`F_2` needs slack below the budget\" is FALSE".
71. L1467-1470, reach: "the harvest's NOT BUILT tag was stale"; "UNSAT cost grows 6-11x per rung, so no upper bound past m41."
72. L1475-1478, L1483-1484: "`[rigorous inequality; the factor is NAMED and NOT BUILT]`"; "What it is checked against still carries a fitted constant `lambda`."

Section 6 opens (L1368-1370): "They are the most valuable entries in the record, because each one closes a direction permanently." Section 8 opens (L1553-1554): "**Do not rederive these.**"

Section 8.1, chain depth, fuel and arity (L1556-1613)

73. L1558-1559, (i): "**`k <= 3` as a universal chain bound** -- REFUTED: `k = 4` exists at (gears `<= 29`, `q = 31`), four qualifying triples, word `(10,21,10)`."
74. L1560-1562, (i): "**`k_max <= 3` everywhere** -- CORRECTED: it held only through 23->29; `k_max = 4` at 29->31 and 31->37, and the `k=4` absence at 37->41 was self-demoted as evidence".
75. L1563-1564, (i): "**`A_kill(M -> q') <= 3` as a universal fuel cap** -- FALSE at 47->53, where `A_kill = 5` exactly, the project's only 5-chain."
76. L1565-1566, (i): "DEAD, not deferred: `A_kill = 5` forces depth `>= 6` and `Q_6(47;18) = 174 > 171`."
77. L1567-1568, (i): "FALSE; the first 5-chain `(18,35,18,35)` is realised."
78. L1569-1570, (i): "**`L <= 3`** -- REFUTED: `L(47) = 4`".
79. L1571-1572, (i): "**`L_pad <= 2` persists** -- REFUTED: `L_pad(47) = 3` measured".
80. L1573-1575, no refuting instance: "**(B), \"`L(M)` bounded by an absolute constant\"** -- RETIRED as probably false in the limit and never needed: `L = O(F/q')` is a theorem and `F/q'` is measured 0.54..2.64 and growing."
81. L1576-1579, (i): "the CONCLUSION stands, the MECHANISM is refuted: padded letters are FULLY VISIBLE to gears 5 and 7 (they refute 13 of 26 non-bare 2-words at m47)."
82. L1580-1583, (i): alternation-pair predictor "REFUTED by its own pre-registered test at 53->59: `(20,39)` IS realised ..., yet `(20,39,20)`, `(39,20,39)` and all longer alternations are ZERO".
83. L1584-1586, (i): "**R49's identity `N = max(2, A_relax)`** -- REFUTED at m37 (`A_relax = 2`, `N = 3` ...) and again at m41".
84. L1587-1589, (i): "**Litcap as a predictor of realised arity**".
85. L1590-1592, (i): "FALSE: over all 1,225 pairs the spectrum is `{2,3,4,5,6,8,10,140}`".
86. L1593-1595, (ii): "**\"The truncation arity grows\"** -- self-corrected: the growing sequence was the RESIDUE arity, and a residue-qualifying run is not a kill chain (T3 forbids two same-class letters in a row)."
87. L1596-1599, (ii) about a count: "**Holt-Rudd's counting bounds `L(M)`** -- PROVABLY NOT, from the count alone: a `k`-run occupies at most 2 copies and exactly 1 unless every letter is padded, WHATEVER `k` is."
88. L1600-1602, (i), an implementation error: "WRONG, it is 2: `arity_ladder.py` HARDCODED the `m=1` and `m=2` entries".
89. L1603-1604, (i), an implementation error: "should read 1,253 / 15,019".
90. L1605-1608, (i): "ALL a one-window artefact: every fuel site fires exactly once per new-machine period ..., and alignment is a DENSITY factor, never a COUNT factor."
91. L1609-1610, (i): "**\"Fuel `k_max` and the record are decoupled\"** -- WITHDRAWN, same one-window artefact."
92. L1611-1613, reason given: "WITHDRAWN: it used the cap-6 theorem, which is stated for LITERAL chains; padded runs are not capped by it."

Section 8.2, the merge law, the criteria, and the record (L1615-1681)

93. L1617-1620, (i): "**M1** ... REFUTED: ... it contains `49 = a+q'` at m31, `55, 68` at m37, `57, 72, 86 = 2q'` at m41".
94. L1621-1624, (i): all-depths word-free criterion "FAILS from 43->47 on with machine-verified witnesses (`Q_7(43;16) >= 152` at `k = 110,350,776,715,218`; `Q_7(47;18) >= 177` at `k = 41,120,916,229,562,503`). It kills that form, not the budget inequality."
95. L1625-1628, (i): plain criterion "FAILS (152 vs 150, 177 vs 171), and the failure is in the CRITERION".
96. L1629-1631, (i): literal-only merge algorithm (same instances as item 12).
97. L1632-1634, (ii): "**The adjacent-frame chain condition `{phi, phi+1}`** -- WRONG FRAME: its `k=2` count is `prod(q-4)`, the domino count; the k-frame teeth are never adjacent."
98. L1635-1637, (i): "**`G_2 <= F + q'`** ... fails from rung 47 (152 > 149, 174 > 170)".
99. L1638-1641, (i): "**`SPEC_3` and `SPEC_4`** ... UNSOUND on the counterfactual family (30 and 5 unsound cells) ... `SPEC_5` is sound but certifies 0.3-1.2% where word-legality certifies 96-100%."
100. L1642-1645, (ii): Round-28's framing "CORRECTED".
101. L1646-1647, (ii) plus (i): "numerically sufficient but LOGICALLY CIRCULAR, and its slack thins to 0 at 41->43."
102. L1648-1650, (i): "REFUTED by the slack sweep".
103. L1651-1654, a closing REVERSED: "**Round-22's \"no bounded state certifies at 29->31\"** -- OVERTURNED by the history ladder: `A_3 + phase 385` certifies (72 <= 74) and `A_4` ... is EXACT at all seven scannable steps. The missing object was the machine's dictionary of realised 4-tuples, not a finer congruence."
104. L1655-1657, (i): "the qualifying sub-digraph has a CYCLE at m23, m29, m31, so the longest qualifying path is INFINITE; `A_5` would not fix m29 either."
105. L1658-1661, (i), an implementation error: "an implementation artefact ...; the corrected marked spectrum is exact in all 30 entries and the 29->31 verdict REVERSES."
106. L1662-1664, an implementation error: "wrong, built before the vacuity fix; ... any earlier use of an individual `Q_j` from that table must be re-checked."
107. L1665-1666, no instance: "**\"The open part of (D) is four addresses\"** -- SUPERSEDED within the same round".
108. L1667-1668, (i): "REFUTED by Mechanic's own table: the peak is terminal at `M <= 23` and INTERIOR at m31 (5 of 7) and m37 (7 of 8)."
109. L1669-1671, (i): "**The drift recursion** ... REFUTED (reachability 18/20 -> 0/4 and 1/2); the honest law is LOCAL, `address = pin(word)`."
110. L1672-1674, (i): "cross-machine full-shape recurrence is ZERO at all five machines; observed halves are 3.2% of admissible and disjoint per machine."
111. L1675-1678, (i): "**The 2n-gap reordering as a route to `F`** -- REFUTED BY ITS OWN PROOF: over 60 admissible re-choices of the teeth the distinct-difference count stays `2n = 8` while `F` ranges over `[10,18]` ... Marked a CLOSED LINE."
112. L1679-1681, (i): "**The mex law** ... held to `y = 37`, FAILED at 41 (gave 20 against the truth 87); any rule carrying a bounded number of teeth per gear must under-block."

Section 8.3, the corridor, residues and padding (L1682-1743)

113. L1684-1686, (ii): "REFUTED: `CORRCAP` is INFINITE from 53->59 on".
114. L1687-1689, (ii): "corridors constrain WHERE, never HOW BIG."
115. L1690-1692, (i): "adds EXACTLY ZERO exclusions anywhere tier A did not, at all 16 word-step pairs; \"B is not a tier at all here\"."
116. L1693-1695, (i): "neither a finer modulus nor more history buys one unit."
117. L1696-1698, (i): "0 of the 1,225 `(span, flank-sum)` classes mod 35 are blocked".
118. L1699-1701, (i): "**`p <= 2`** ... NOT provable from the AP lemma: the `(0,1)` and `(1,0)` triples survive and are corridor-feasible first at `q' = 43`".
119. L1702-1704, (i): "EXPIRES exactly at 37->41 ... \"Yes for machines up to 31, and no asymptotically.\""
120. L1705-1706, reason given: "TOO STRONG: the SHAPE law is permanent but the COUNT `p` is not, and `span <= F + O(q')`, not `O(q')`."
121. L1707-1708, (i): "FALSE: machine 29 has `F = 43 >= 41` yet `supply(29,41) = 0` exactly."
122. L1709-1710, (ii): "WRONG NAMING: by `onset_gate` it is precisely the NO-PADDING regime".
123. L1711-1714, (i): "RETRACTED by its own author when `hist_37[41]` gave supply ~6.08e4 not ~1e6".
124. L1715-1716, (i): "REFUTED: measured 2.27e-4, 7.54e-7, 9.73e-6, 4.23e-6 is erratic and non-monotone".
125. L1717-1719, (i): "at best half the story: the crossover is a PADDING ONSET (the best literal configuration reaches only 71 against the record 88)."
126. L1720-1722, (i) and then a label: "residual interior demand has positive slack (8-16 spare strikes) at every `g`; gap 24's absence is arithmetic selection plus rarity, NOT impossibility. \"Don't hunt one.\""
127. L1723-1725, a closing REVERSED: "**\"No smooth law, only the histogram\"** ... itself wrong: the law is multiplicative and arithmetic".
128. L1726-1728, (i) with a label: "it IS the corridor condition mod 35 by CRT, so it adds NOTHING ...: it answered ZERO of the 27,197 superset-YES queries".
129. L1729-1732, (ii), cited `mirror-parity-laws.md` 9.4, 7.1: "NO: `R_J` is span-preserving ... and the group `Z/2` is proved to be the ceiling."
130. L1733-1735, (i): "**\"Extremal implies palindromic\"** -- FALSE at `J = 3` and `J = 4` ...; TRUE only at `J = 5`."
131. L1736-1738, (i): "REFUTED: `span_self(j) = F_j` exactly at m7 (`j = 3,7,9,11,14`) and m11 (`j = 11`)".
132. L1739-1740, (i): "the tightest is 0.7059 at m23, so `> 0.70 F` holds and `> 0.71 F` would FAIL."
133. L1741-1743, (ii): "WRONG AS WORDED: ... `alpha_1(p)` is ODD at every gear, so the pole phase is unattainable at EVERY gear."

Section 8.4, spectrum, flatness, flanks and envelopes (L1745-1796)

134. L1747-1749, (i): "FALSE at 29->31 (`F_5 - F = 42` against `q' = 31`); raw flatness fails 5 of 15 machine-depth pairs. Later re-read as \"a refutation of the WRONG DEPTH\" and repaired by the suppression law."
135. L1750-1752, no instance: "SUBSUMED: no separate assumption about winning depth is needed".
136. L1753-1757, (i): "**Monotone flank envelope as a machine law** -- FALSE, six violations with addresses".
137. L1758-1759, (i): "**`FS <= F`** -- FALSE: `FS/F = 1.09` at 13->17 and 1.12 at 29->31; and round 14's `FS < F - q'/6` was a REQUIREMENT misread as a derived fact."
138. L1760-1762, (i): "correct and kernel-worthy ... but OFF-TARGET: the binding flank pairs are MID-SIZE, never maximal (largest single flank 0.16F to 0.81F, never F)."
139. L1763-1766, (ii): "this is a THEOREM that the invariant route dies."
140. L1767-1769, (ii): congruence-class potentials at any modulus.
141. L1770-1772, (i): moment / PSD / Chebyshev routes.
142. L1773-1775, (ii): L1 character bound.
143. L1776-1778, (i): "HOLES break it (true counts 21/41/113/183/363/549/981/1813/2467 at m11..m41)".
144. L1779-1780, (i): "REFUTED: it is a CROSSING, not a limit (`-0.5778` at m37, `+0.0403` past `-1/phi` and still rising)."
145. L1781-1783, (i) and (ii): "REFUTED twice: unattainable exactly (a parity obstruction) and, on exact cyclic data, a monotone DOWNWARD ladder".
146. L1784-1786, correction: "WRONG AS WRITTEN ... Everything item 29 concludes survives."
147. L1787-1788, (i): "OVER-SPECIFIED: independence alone clears every constrained case by 170x to 201,381x."
148. L1789-1790, stated without numbers: "\"uncorrected, the bound appeared to clear the requirement everywhere tested; corrected, it does not.\""
149. L1791-1793, (i): "the object DOES NOT EXIST at the named cell: the lifted LP's limit polytope is EMPTY there ... \"I had built a frontier out of a symptom.\""
150. L1794-1796, (i): "REFUTED: 32 of 92 decided cases carry EXACT in-polytope refutations".

Section 8.5, the onset, the transfer, and the teeth (L1798-1844)

151. L1800-1801, (i): "REFUTED: the inflation onset is at span 68".
152. L1802-1805, (i) without quoted numbers: "ALL THREE FAIL out of sample; each had fitted the single round-27 data point."
153. L1806-1808, (i) with (iv) wording: "**H1** ... KILLED: it holds 11/12 against a base rate of `3 sum(1/q') = 1.291`, i.e. one observed against 1.29 expected, and it HOLDS at m31 while all three of m31's failing rows FAIL there."
154. L1809-1813, (i): `Pcong` "REFUTED on the counterfactual family".
155. L1814-1817, (i): lemma A0 "FALSE: `g_L` and `g_R` are at LAG 2 ...; 41-100% of depth-3 violators have middle exactly `s_min`."
156. L1818-1824, (i), three in one entry: "**The three \"mechanism\" candidates for the low-`F` outlier** -- ALL REFUTED, all three in the same shape ...: angular coherence (refuted IN THE SIGN ...); \"the teeth are the reciprocal of a small integer\" (... argmin at `m = 12`, not the twin's `m = 6`); and localisation in `(v_5, v_7)` (the top-variance gear is 7 or 11, never 5; no gear explains more than 9%)."
157. L1825-1827, (i): "NO: 59.0 / 37.2 / 49.3 percentile at the three largest steps, undistinguished."
158. L1828-1830, (i): "REFUTED by exact full enumeration: it ranks 1716th of 11550 on overcount and 2536th on lone".
159. L1831-1833, (ii): "REFUTED: over full periods sharing changes nothing (`prod(q-2)` conservation) ... so ZERO new openings."
160. L1834-1836, reason given: "REFUTED: any two gears' short umbrellas are concentric at joint shields ... One mechanism total."
161. L1837-1838, (i): "REFUTED: hub-rate/ambient 0.999 / 1.006".
162. L1839-1841, (ii): "REFUTED by a two-line theorem ... VACUOUS at any order."
163. L1842-1844, reason given, no instance: "\"the mirror of the survivor set is the survivor set, and the symmetry constrains nothing about position. Closed.\""

Section 8.6, the section and the window (L1846-1886)

164. L1848-1851, (i): S4 "REFUTED as stated and EXPLAINED by the boundary".
165. L1852-1854, (i): "REFUTED as NUMBER-strikes (up to six at wide rungs)".
166. L1855-1858, (i): V4 "REFUTED: 46-48% at `q' >= 1000`; the 11.7% was a WINDOW AVERAGE ...".
167. L1859-1862, (i): pre-registration C "REFUTED, and the refutation is the finding".
168. L1863-1864, (iii): "overstated: it is STRONGER (a dead section is a twin gap `>= 4 sqrt(x)`)."
169. L1865-1866, no instance: "**\"The real machine grows, untouched happens exactly once\"** -- WITHDRAWN as overstepping the line of enquiry."
170. L1867-1869, (i): "REFUTED: nudge home 595 ... `3569 = 43 x 83`."
171. L1870-1872, (ii): "SUPERSEDED by the SQUARE GATE".
172. L1873-1875, (i), an implementation error: "BUG: ... one false twin per large window."
173. L1876-1877, (i): "FALSE as a universal statement: 310 of 442 real windows have a twin-free onset prefix."
174. L1878-1880, (iv) by wording: "EXACT BUT TRIVIAL (`T = g(2p+g)/6`), and the \"hostile thin band\" reading is a DENSITY ARTEFACT."
175. L1881-1883, (i), with an outside name: "REFUTED: `L = 14` at `k = 46,133,660,494`, Poisson-consistent with the constellation model, no deficit against Hardy-Littlewood. \"Do not build bounds on 13.\""
176. L1884-1886, (i): "CORRECTED: none of the six `L=13` instances is strictly L/R alternating (the landmark reads `RLLRRLLLLRLRL`)".

Section 8.7, the covering-bound line and the early routes (L1888-1960)

177. L1890-1892, (i): "`{5,7,11}` has 56 failures of which 55 are NOT uniformly adjacent; 511 of 512 for `{5,7,11,13}`."
178. L1893-1896, (i): gear-3 lemma "REFUTED by `{3,5,7,11,13,17}` with separations `(1,3,3,3,3,3)` at `L = 6`: `N(6) = 148485 > 147584.435` ... \"The third overclaim in this area.\""
179. L1897-1899, (i): "FALSE and badly: they RISE, by up to 63% above `2/q`, failing at 36 of 53 values of `L` at `y = 17`. \"Gear exhaustion is not the mechanism\"".
180. L1900-1901, (i): "fails narrowly: once at `y = 17` (`L = 2`, short by 2.6%), twice each at `y = 11` and 13."
181. L1902-1904, (iii) with a reason: "**Negative association / Harris / FKG as tools** -- the wrong tools: the escape indicators for one prime come from a CYCLIC SHIFT of a fixed pattern, and cyclic-shift families are not negatively associated in general."
182. L1905-1907, (ii): "TRUE but CIRCULAR: it presupposes `F_h`".
183. L1908-1910, (i) and (ii): "closed for two independent reasons: the antidictionary is infinite, and recovering the counts needs the automaton WEIGHTED by the CRT measure, whose weights are the counts themselves."
184. L1911-1912, (i): "FALSE: `{3,5,7}` at `a = b = 6` gives `N(12) P = 630 > N(6)^2 = 576`."
185. L1913-1915, (ii): "the hypothesis is false: if `S` lies inside two residue classes mod `q_n` the last gear covers it alone".
186. L1916-1917, (i): "**Log-concavity of `N`** -- FALSE, fails at `L = 3`".
187. L1918-1919, (i): "FALSE: `R_1` peaks at 1.705697 near `q = 83` then falls to 1.679767."
188. L1920-1921, (i): "a NORMALISATION ARTEFACT: the exact integer differences were GROWING".
189. L1922-1924, (i): "at `y = 71` the predicted 51 and 57 rank 19th and 21st of 21, the LOOSEST."
190. L1925-1927, a closing REVERSED: "**\"The per-J recipe does not scale\"** -- ITSELF REFUTED: 2,548 contributing terms at `L = 39` against a predicted `5.5e11`."
191. L1928-1930, reason given: "SUPERSEDED: the adjacent-frame `L = 1` is a grid artefact with no column-frame counterpart".
192. L1931-1932, (i): "SUPERSEDED: it drifts down to ... `0.54477`."
193. L1933-1936, (ii): "THEY CONTRADICT ... At most one of the two is true."
194. L1937, (i): "FALSE at 6 of 12 steps."
195. L1938-1940, (i): "refuted by filling in `y = 37`, where `C = 1.354`".
196. L1941-1943, (i): "BOTH FALSE: at `y = 29` `F_2 = 55` comes from the adjacent pair `(30,25)`, and `F_2 - F` reads 2, 4, 5, 7, 6, 5, 12".
197. L1944-1945, (i): "`{3,3,15}` satisfies both and violates the claim."
198. L1946-1947, (i): "the rigorous version's side condition `u < 1/(2 F(2,z))` fails at every step and worsens with `z`."
199. L1948-1949, (i): "`F_2/F_1` climbs 3.00 to 5.61 with no ceiling."
200. L1950-1952, (ii): "\"the extension exists, and provably does not help\": `lambda(m)` is not a function of `m mod P(y)` for any `y`."
201. L1953-1955, reason given, no instance: "the spectrum contains no compression of the localisation information."
202. L1956-1957, (ii): "pinning needs `q - 2 = 1`, which happens only at gear 3."
203. L1958-1960, (i): "SCOPED DOWN to a first-flank fact only; the max flank part grows 7 -> 13 with `y`, and no corridor CAP on `F_2 - F` was found."

Section 8.8, errors caught by the kernel or by a gate (L1962-2000)

204. L1964-1966: `F_2` encoding "a REAL ERROR caught by `decide` (Python confirmed 1,296 counterexamples)".
205. L1967-1968: gear 3 modelled as a run-breaker "WRONG: gear 3 FILTERS the candidate list".
206. L1969-1970: "The linear-close defect ... found by the mirror parity law on first use."
207. L1971-1972, a closing REVERSED: "\"Tier C caps at machine 19\" -- an ARTEFACT OF THE OLD ENCODING".
208. L1973-1974: "UNSOUND combined with left-tautness (reflection maps left-taut to RIGHT-taut coverings); removed."
209. L1975-1977: "own bug: letters are `q'`-sized VALUES while the claim is about RESIDUES. Corrected, zero mismatches."
210. L1978-1979: "NOT A CONFLICT".
211. L1980-1981: "it is the SUPPLY ...; a link additionally needs its endpoint on a tooth, about 1,400 of them."
212. L1982-1984: "a same-tooth adjacency is a legal PADDED link, not a violation."
213. L1985-1989: three arithmetic bugs (rotation floor; spectral CRT component; inverse branch swap).
214. L1990-1992: `L=6` pruning rule "a BUG ..., producing negative gap counts and hazard -1.43."
215. L1993-1994: "The `psi` factoriser bug".
216. L1995-1997, (i): harvester's own prediction "REFUTED by its own computation in the same round (`h_2(17) = 192`, holds with 29.4% margin)."
217. L1998-2000, (i) with (iv) wording: "the computation says the OPPOSITE ... DENSITY WINS."

### f. LOOSE ENDS

Section 9 of the document is itself a list of these ("Only items the record itself flags as open,
unbuilt or unstated", L2005). Its 58 numbered items are reported first with the document's own
numbers, then the four "absences" of 9.6, then loose ends stated in sections 0-8 that section 9 does
not list.

Section 9.1, the crux (L2008-2031)
1. (9.1 item 1) L2010-2014: "**Is `L_pad(M)` bounded?** This is now the WHOLE of requirement (B) ... What is left is the COVER half at full depth on the NON-BARE words only." (also L838 "**Nothing on record bounds `L_pad`.**")
2. (item 2) L2015-2018: "**Is `L(M) = A_kill - 1 = D_g - 1` bounded at all?** Open; `L(47) = 4` is the current maximum and the row is non-monotone." (also L680, L689)
3. (item 3) L2019-2022: "**(A-pad): the `F_3`-wall event.** ... Named question: does the `F_3`-wall event recur, and when it does, does the increment law fail by exactly `F_3 - F_2 - s_min`?"
4. (item 4) L2023-2025: "**(D2), the depth-2 slack `S_2 = F + q' - F_2`** ... \"no instrument on record supplies it\"."
5. (item 5) L2026-2028: "**Is the spectrum bound on `L` tight infinitely often?** ... Cheap test named: the full 23->29 family."
6. (item 6) L2029-2031: "**The uniform order.** Nothing says which `m` makes `A_m` nilpotent and tight; ... the cover half is the only supplier."

Section 9.2, named constructs not built (L2033-2055)
7. (item 7) L2035-2037: "**The coverability spectrum `COV(M)`** ... Proposed at the end of round 17/19, never built." The same document at L1467-1468 says "`[BUILT in round 20: research/cov_sat.py ...; the harvest's NOT BUILT tag was stale.`" and at L1544 says "both named in the record and neither built". The three statements stand side by side.
8. (item 8) L2038-2040: "**The renewal factor** ... \"That single factor is the ENTIRE remaining gap between the rigorous exposure bound and sufficiency. I did not build it.\""
9. (item 9) L2041-2044: "**The counted occurrence census of every realised legal word by CRT enumeration at m41..m47** ... NAMED, NOT BUILT; it is what makes `F(M+q')` scan-free at the short-word steps, and what would decide the three failing `Phi` rows at m31."
10. (item 10) L2045-2049: "**Is `Ghat` computable below a scan?** The whole layered walk -- and therefore the anchor-235 floor -- reduces to that ONE object".
11. (item 11) L2050-2052: "**The phase-saturation ceiling of the PADDED alternation family** ... NAMED, NOT BUILT."
12. (item 12) L2053-2055: "**`c_q(g1,g2)` at the padded lag, and the full gap correlation function** ... \"bigger build, and where the complexity actually lives\", explicitly not built."

Section 9.3, open questions in words (L2057-2121)
13. (item 13) L2059-2063: "**Why is `Phi(q')` twice as large relative to `F_2` at m31 as anywhere else?**"
14. (item 14) L2064-2066: "**Is there a statement \"the padded letter's flank envelope obeys a DIFFERENT law\", or is the padded letter simply where the literal analysis stops applying?** Named, unanswered."
15. (item 15) L2067-2068: "**Why does a record-size gap of a CRT word have only small neighbours?** Named as \"the part with no teeth in it at all\"."
16. (item 16) L2069-2071: "`spearman(L, n_0) = +0.311` ... an unstated statement about the OLD machine's gap histogram at multiples of `q'`. UNCLAIMED."
17. (item 17) L2072-2076: "**The residue law of the gap histogram and its machine-independent phase** ... UNEXPLAINED. And the residue law does NOT predict the holes."
18. (item 18) L2077-2079: "**Does the family-wide record law survive the ASYMMETRIC family** ...? ... Cheap at m11/m13, NOT RUN."
19. (item 19) L2080-2081: "**Is `d_0` the whole depth-2 story?** ... is `F_2 <= max(2 d_0, F + c)` for a small `c` on the family?"
20. (item 20) L2082-2084: "**The `{5,7}` admissibility cap at the corpus rungs** ... Named as the next step, UNCLAIMED."
21. (item 21) L2085-2088: "**Prove the onset law, or find its first failure.** The natural next test is 41->43".
22. (item 22) L2089-2091: "**The mechanism of the low-`F` outlier is OPEN** with three candidates dead; the effect is an INTERACTION spread over the whole tooth vector, not a main effect of any gear."
23. (item 23) L2092-2094: "**Does partial level 3 (triple moments on selected gear triples) certify `L = 25` at m19, and WHICH triple is the obstruction?** Named construct, not built."
24. (item 24) L2095-2097: "**A mod-4 lever** ... the two remaining candidates (a free `Z/4` action on a subset of configurations, or a pairing not induced by a map of `Z_P`) are untouched." (also L1035)
25. (item 25) L2098-2102: "**The first-moment transfer** ... what is missing is not a sharper inequality but an unconditional TRANSFER of that first moment ... That is Wall V with its scale named."
26. (item 26) L2103-2106: "**The query count / decision cost** ... the RATIO to that cap is unbounded and the count is strategy-dependent".
27. (item 27) L2107-2109: "**The 41->43 and 43->47 rungs by the realisability chain** ... the transfer superset stalls at 222 under three settings."
28. (item 28) L2110-2111: "**Whether `lim L0 = 32`** over all gears (the 32-cap) -- ... run only through gear 23." (also L245-247 "nobody has run it")
29. (item 29) L2112-2115: "**Uniformity of the near-top word grammar** -- named as \"the one open piece\" of a machine-independent `alpha_1`; never closed."
30. (item 30) L2116-2118: "**The self-reference question, left live:** whether the self-blocked set at a level -- which is PRECISELY the previous level's twins -- CONSTRAINS that level's opening set, rather than merely being subtracted from it."
31. (item 31) L2119-2121: "**Identifying a factor-restriction mechanism that is neither order-type nor congruence-type** -- or showing the two types are exhaustive".

Section 9.4, formalisation gaps (L2123-2155)
32. (item 32) L2125-2127: record law derived in the kernel from the walk.
33. (item 33) L2128-2129: "**The depth-sum identity's kernel GLUE**".
34. (item 34) L2130-2132: "**The generator's soundness bridge above 11->13**".
35. (item 35) L2133-2135: "**`Census29P` / `Census31P` are one-period claims and will not be kernel-checked**".
36. (item 36) L2136-2137: "**The (A) word-list ENUMERATION as a kernel object** -- currently computed, not checked; proposed as a target and not executed."
37. (item 37) L2138-2140: "**`F_2(59) <= 173` carries a span condition** ... the upper half needs `F(61)`, which the project does not own".
38. (item 38) L2141-2143: "**The mirror lever where it pays** ... at machine 29 the base case `opSeq(N-1)` is not reachable by a walk".
39. (item 39) L2144-2147: "**Formalising the spectrum `F_j` / per-`J` runs** -- assessed and deliberately NOT built (\"formalising `F_j` would formalise a route already known not to close (D)\")".
40. (item 40) L2148-2150: "**The `n > 3` gear inclusion-exclusion** ... nothing conceptually new, deferred."
41. (item 41) L2151-2152: "**The quantitative half of the `g = 2` uniqueness theorem** ... PRICED, NOT FORMALISED."
42. (item 42) L2153-2155: "**The exponential-witness construction** -- stated but not machine-checked".

Section 9.5, computations named and not run (L2157-2197)
43. (item 43) L2159-2160: exact m41 4-tuple census "the remaining paid population is 711,279 reverse classes".
44. (item 44) L2161-2163: "**`F(2,53)` / `F(2,59)`** -- named as the decisive measurement and never completed ... Every strategic choice in the growth-law question depends on it."
45. (item 45) L2164-2166: "**The `y = 19` decision for Ziller-Morack Conjecture 6** -- honest status UNDECIDED".
46. (item 46) L2167-2168: "**The `k_win >= 4` hunt at machines 31, 37, 41** -- running at filing, outcome not on record."
47. (item 47) L2169-2170: "**The `L = 15` saturated-run hunt** -- never landed; last status 69.5%".
48. (item 48) L2171-2172: "**The 31->37 site-residue histogram over the full 3.34e10 period** -- still running at write-up, no result reported later."
49. (item 49) L2173-2175: "**The double-padding hunt in general** -- \"plausibly COMPUTATIONALLY OUT OF RANGE rather than merely unobserved -- an honest limit, and a case where only a structural argument can decide.\""
50. (item 50) L2176-2177: "**Extending the AP lemma to gear 7** (\"do SIX openings in `q'`-AP become forbidden?\") -- offered at round 16; no round reports it."
51. (item 51) L2178-2179: "**The medium-medium adjacency question for `alpha_1`** ... never reported as closed."
52. (item 52) L2180-2181: "**Late steps of the per-gap budget audit** -- NOT VERIFIED: steps beyond 23->29 for any `d`, and `gcd` classes 7, 21, 35".
53. (item 53) L2182-2184: "**The 37->41 and 41->43 next-step padded tests** -- priced but not run; confirming that their winners are literal would show the padded tier is intermittent rather than growing."
54. (item 54) L2185-2187: "**The falsification criteria (a)-(e) for the `k_max` census** ... filed, not resolved."
55. (item 55) L2188-2189: "**The closed form for the multiplicity growth `S_pair/n2`** -- no closed form fitted ...; never returned to."
56. (item 56) L2190-2192: "**The layer-band descent** -- STOPPED after one page at limit event T1, and flagged as an UNEXAMINED MACHINE EVENT: the thinnest bands sit exactly at twin endpoints, \"so far treated only as an obstacle; uninterrogated as a mechanism\"." (Compare closing 174, L1878-1880, where the same observation is closed as "EXACT BUT TRIVIAL ... a DENSITY ARTEFACT".)
57. (item 57) L2193-2195: "**`add_gear` iterating on its own** -- it does not iterate, because computing `F` two gears ahead needs the new gap WORD rather than its maximum".
58. (item 58) L2196-2197: "**Reflection pairing and window-and-divisor lockstep** -- two routes named \"worth trying next\" in the twin-prime-program and never returned to under those names."

Section 9.6, absences (L2199-2212)
59. L2201-2205: "**No matrix or transfer-matrix formulation of the machine exists** anywhere in the archive or the early design documents."
60. L2206-2208: "**No gear-order sorting rule exists.**"
61. L2209-2210: "The words CORRIDOR and LITERAL CAP do not appear in the early design documents at all".
62. L2211-2212: "The lateral archive file has NO ROUND 19; the constructor file has NO ROUND 7 ...; the mechanic file ends at ROUND 17."

Loose ends stated in sections 0-8 and not listed in section 9
63. L230-236: the harvest disagreement on the completeness lemma (`n <= 5` against `n <= 3`) is printed and not resolved.
64. L495-496: "Prior art to cite: Ziller 2020, arXiv:2007.01808, Prop. 2.7".
65. L517-518: an arity-1 refutation "was undecided past 250 s at m41".
66. L570-571: "To collect the saving the kernel needs the opening LIST as an object."
67. L620: "`FS_max` is the sole open input."
68. L778-779: "Prediction on record: `F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` have non-legal middles." No outcome is given.
69. L798-799: "`c_A = 4` is a LITERAL-letter constant, so that closure is conditional on the open padded case."
70. L834-835: "`(35,71,35)` undecided at 6e7 nodes".
71. L857-858: "Not delivered: m43 and m47 profiles; 2 at m37 and 10 at m41 are refuted but unattributed."
72. L875: "m41..m47 rows labelled PROXY".
73. L887-888: Kleene identity "is not kernel-checked".
74. L897-899: "The CONVERSE is not formalised, and a potential valid at every machine at once is not known".
75. L965-966: "The upper side `F' - F_2` is the whole content."
76. L1044: the mirror counting half "instantiated only at m11."
77. L1116-1117: "The open link is the per-step statement itself".
78. L1150-1155: "Two binnings are on record and they report different minima, so both are printed ... The two agree in kind, not in bin structure."
79. L1192: "8/10 gates" (the two gates that did not pass are not named).
80. L1232-1233: "no formula collapsing the recursion has been found."
81. L1355: "it explains the SIGN, not the size."
82. L1410: "\"No counter of any kind\" is labelled JUDGMENT, NOT RESULT."
83. L1421: "the m19 SDP verdicts are numerical and flagged".
84. L1470: "no upper bound past m41."
85. L1483-1484: "What it is checked against still carries a fitted constant `lambda`."
86. L1663-1664: "any earlier use of an individual `Q_j` from that table must be re-checked."
87. L1724-1725: the closed form `c_5 c_7` accounts "for about a quarter of what was called noise" (the rest is not accounted for in the text).
88. L1804-1805: "Only the recursion form, intersected with the transfer's own emissions, survives."
89. L1935-1936: "At most one of the two is true." (which is not said)
90. L1959: "no corridor CAP on `F_2 - F` was found."
91. L1748-1749: raw spectrum flatness "Later re-read as \"a refutation of the WRONG DEPTH\" and repaired by the suppression law" (the suppression law is not stated in this document).

### g. CONSTRUCTION ARGUMENTS (and the line where each stopped)

1. L28-29, L1084-1086: "a machine opening lying in `(y, y^2]` IS a twin pair, because a composite there has a prime factor strictly below `y`." Stopped at L1100-1101 ("Beyond the horizon openness is NOT twinhood") and L1119 ("**This is the whole open part.**").
2. L93-94: "every distance between two teeth of one gear is `2u_q` or `q - 2u_q`, and the two sum to `q`." No stop line.
3. L101-102: "`k = 0 mod q` is not a tooth: gear `q` divides the midpoint `6k` there, so it provably divides neither member." No stop line.
4. L107-108: "every gear strikes the column that contains itself." Stopped at L110-112 (the other two tooth patterns "BREAK at prime gaps of 6").
5. L113-116: "`3^{-1} = +-1 mod q` would force `q | 2` or `q | 4`. So if column `x` is struck by `q` then `x+1` is not." Stopped at L348-349: "knowing one gear's hit buys the factor `g/(g-2)` and nothing else."
6. L137-138: "each twin gear pair marks the window above it at exactly two deterministic columns and wastes at least two strikes per window on already-dead columns." Stopped at L146-150: "Sharing moves WHERE the waste lands, never HOW MANY survive."
7. L154-155: "Gear `q` strikes `+-6^{-1} mod q`, never 0, so column 0 is an opening at every machine." Stopped at L155-156: "Its uselessness is on record".
8. L157-164: "a gear striking either would divide 2 or 4 ... So the antipodal gap has length 1 at every machine"; "`W_1(g)` ... is EVEN for every `g >= 2`, unconditionally, so the record gap never occurs exactly once." No stop line.
9. L169-172: "by CRT every relative phase of the other gears occurs somewhere in the period, so there is a position at which none of their teeth falls inside the smallest gear's long arc ...; adding gears cannot shorten it because it cannot remove that position." Stopped at L176-178: "**the law says SOMEWHERE IN THE PERIOD**".
10. L182-183: "With gear 5 present the longest run is 2, so in column space **the opening set is exactly a disjoint union of isolated points and dominoes**". Stopped at L187-188: "What it says nothing about is the spacing BETWEEN the objects".
11. L189-190: "Gear 3 blocks one of any two adjacent columns and gear 5 one of any three spaced 3 apart, which is where the mod-3 law on the record comes from". No stop line.
12. L195-202: "exactly **4** double-kill columns"; "A machine of `n` gears is ONE composite gear ... plus a **crossed cloud** of `2^n - 2` mixed lifts". Stopped at L208-209: "**gaps grow through accumulation of gears, never through the size of one pair.**"
13. L213-215: "`g = 2` is the unique gap with `b0 = 1`, so its split representative `x = u' <= K` is in-window at every scale, unconditionally; every other gap has floor depth `~P/(6g)` and is alignment-conditional." No stop line.
14. L221-224: "an empty carrier forbids that configuration at every machine forever, with no scan." Stopped at L269-274 ("escape distance = 1").
15. L228-230: "A shape with `n` prescribed open columns can be blocked by gear `q` only if `q <= 2n` (two teeth forbid at most `2n` of `q` phases, and CRT makes the gears independent)." Stopped at L230-236 (how far it is claimed is disputed).
16. L240-243: "any 33 consecutive columns contain a column with both members composite, and a stretch of columns each carrying a prime member is at most 32 long -- unconditionally, at every scale, from two gears." Stopped at L245-247: "nobody has run it."
17. L248-251: "by the completeness lemma only gear 5 can block a 3-point shape, so the list is COMPLETE." Stopped at L253-254: "Scope: ADJACENT gaps only".
18. L258-261: "four terms of an arithmetic progression with difference coprime to 5 occupy four distinct residues mod 5, and three residues cannot hold four. So there are NO four openings in arithmetic progression with common difference `q'`". No stop line.
19. L263-265: "An AP of `L` openings has common difference divisible by every gear `q < L+2`". No stop line.
20. L271-274: "any residue exclusion is evaded by a `+-1` slide in one component." (itself a stop for the corridor line)
21. L287-294: "**the `q'` copies realise every deletion phase exactly once, and each opening of `M` is deleted in exactly 2 of the `q'` copies, one per tooth.**" Stopped at L320-322: "They do not say which of those alignments the old machine realises."
22. L306-309: "adding a gear splits each node into `q'` children and kills exactly 2. The tree is **never extinct**". Stopped at L312-318: "following open branches controls OPENNESS, not POSITION."
23. L331-335: "two consecutive openings of the lower machine are both struck by gear `g` at some phase **iff their gap is `0` or `+-d_g mod g`**". Stopped at L344-346: "**the depth is not an algebraic consequence.**"
24. L355-357: "Deleting `k` consecutive openings merges `k+1` gaps, so **every new gap is a sum of consecutive old gaps and the record grows only by merging.**" No stop line (the size of the merge is the open matter, L965-966).
25. L369-371 (T2): "every interior gap of a struck run is `0`, `+2c` or `-2c mod q'`". Stopped at L372-373: "Necessary only -- the cover half (everything else in the stretch blocked) is a separate condition."
26. L374-378 (T3): "Two equal nonzero classes in a row would need `3c` or `-3c in {+-c}`, i.e. `q' | 2` or `q' | 4`. Consequence: two consecutive nonzero letters sum to `>= a + b = q'`." No stop line.
27. L381-384 (T4): "a stretch of length `G` carries at most `1 + G/(q-1)` deletions." No stop line.
28. L388-389 (T5): "at most `~3L/q'` aligned strikes in an interior span of `L`, closed form, every gear, forever." Stopped at L391: "`span/q'` grows along the ladder, so the cap grows."
29. L400-402: "No chain of two or more strikes can exist (its interior gap would need to be `>= q-1 > F(M)`), and every adjacent pair of old gaps IS merged somewhere, because each opening is struck in some lap." Stopped at L406-408: "PROVABLY DISJOINT."
30. L410-412: "deleted points are consecutive openings, so `p_k - p_1 >= (k-1)(q-1)` and `<= (k-1) F(M)`". Stopped at L412-413: "VACUOUS whenever `F(M) >= q-1`".
31. L421-422: "A padded link's interior gap is a positive multiple of `q'` and is one of `M`'s own gaps, so `q' <= F(M)` is NECESSARY." Stopped at L423-425: "**Sufficiency is FALSE** ... Availability is governed by the gap-value SPECTRUM, not by `F`".
32. L434-435: "Each padded link consumes a gap `= 0 mod q'`, so a run of span `<= F(M+q')` carries `p <= F(M+q')/c_d`". Stopped at L436-437.
33. L439-440: "`j = 2` ALWAYS IMPOSSIBLE (by the AP lemma) ... `j = 4` ALWAYS IMPOSSIBLE." No stop line.
34. L443-445: "Two adjacent padded links put three consecutive openings at `r, r+g, r+2g mod 35` ... a 3-term AP inside `E_35`. Impossible for exactly the 12 classes". No stop line ("this never expires", L450).
35. L451-453: "for `3 | e` the step is `q'` with `3` not dividing `q'`, so `r, r+q', r+2q'` occupy all three classes mod 3." No stop line.
36. L459-463: "Inside a chain, kills sit at the two teeth alternately, so the spacing word's FIRST entry fixes the orientation and hence a SINGLE firing residue ... **every fuel site fires exactly once**". Stopped at L467-470: "There is no surviving fraction to multiply a ceiling by".
37. L474-477: "if its span is `< s_min(q') = min(a,b)` then `|X u (X+s)| = 2(j+1)` and all `2(j+1)` hitting copies are distinct". Stopped at L481-483: "**every stretch that matters is above the threshold**".
38. L484-486: multiplicity "`0` if the gap word is illegal, `1` if it is legal and contains a literal letter, `2` if it is legal and every letter is padded". Stopped at L488-489.
39. L490-493: "a realised `m`-tuple of consecutive gaps SURVIVES adding a gear, because the pattern forbids at most `2(m+1) < q'` phases and CRT supplies a lap with an admissible one". Stopped at L495: "The hypothesis is SHARP (first failure at `m = 6,7,8,9` for `q' = 11,13,17,19`)."
40. L502-509: "by CRT a column IS a phase vector ... The period never appears". Stopped at L515-518 (cost: the cover half "costs `2^{|Y|}` in the worst case").
41. L522-526: "The newly activated gear's ENTIRE novel workload is (1) ... and (2) ... Everything else in the fresh band is closed by the old gears." Stopped at L530: "\"The tower's complexity lives in the number of layers, never inside one.\""
42. L532-535: "a gear supplies nothing below `q^2` ... So a gear first matters at all in its own section". No stop line.
43. L553-554, L567-569: "the record of the next machine is a maximum, over `g` phases, of \"gap before + run span + gap after\" computed on one lower period"; "a run of one deleted opening merges exactly two lower gaps". Stopped at L569-571.
44. L585-589 (R68): "some translate `x + jP(M)` with `jP(M) = r (mod q')` is a run of `M` with the same gaps in which `q'` strikes EVERY interior." Stopped at L600-603: "**There is no slack in it to exploit.**"
45. L611-613: "Because every site fires exactly once per new period, **residues drop out of the record question entirely**". Stopped at L620: "`FS_max` is the sole open input."
46. L628-629: "A degenerate gear (`q' | e`) has ONE tooth, the frame letter set collapses to `3q'`, and `F(M+q') = F_2(M)` exactly." No stop line.
47. L636-641: "CRT gives a translate in which interior `i` is congruent to gear `q'_i`'s own tooth, for every `i` at once -- every interior dies." Stopped at L648-650.
48. L654-657: lap-phase transfer. Stopped at L663-665: "a CERTIFICATION is conditional on the span cap, a FAILURE is not ... the walk must stop on its RUNNING MAXIMUM."
49. L668-671 (R89): "legality constrains only the middles." Stopped at L679-680.
50. L682-685: "both count co-deletable runs of consecutive `M`-openings, and word legality (\"prefix-sum range `<= 1`\") IS \"all in one two-class set\"." Stopped at L689: "`D_g` bounded is OPEN."
51. L691-694 (R90): "A padded middle leaves the tooth fixed, a literal middle flips it ... A LITERAL even-`J` chain therefore starts and ends ON THE SAME TOOTH". Stopped at L696-697: "Literal chains only".
52. L707-708: "Every qualifying merged stretch is such a sum, so the budget inequality follows from `Q_{ell+2} <= F(M) + q'`." Stopped at L711-715.
53. L720-722: "not one is congruent mod 53 to a legal letter, so it can never be merged". No stop line.
54. L724-731: spectrum-plus-depth certificate; "one extra unit of `A_kill` admits one more level of the `F` ladder, costing 7-16 units, while the budget gains only `q' - q'_prev` (4 to 6)." Stopped at L732-735.
55. L736-739: "Deleting either flank of a word-legal `J`-run leaves a word-legal `(J-1)`-run". Stopped at L742-744: "It does NOT reach `J >= 4`".
56. L745-750: "the `J-2` middles alternate between classes `a` and `b` ... **The flank envelope collapses at rate `q'` per two levels -- which is why the deep layers are the cheap ones.**" Stopped at L750-751 (the correction).
57. L761-762: "`eps = O(1)` is a CANCELLATION, not a smallness (`d = 27`, `g_out = 28` at m31)." No stop line beyond L764 (refuted at padded cells).
58. L776-777: "The recurrence is a residue event with base rate `3/q'`, so it WILL recur". Stopped at L777-778: "labelled arithmetic luck per step, never a law."
59. L788-790: "class minima are `a`, `b`, `q'`; T3 makes two consecutive nonzero letters sum to `>= q'`; attainment gives `span <= G - 2`". Stopped at L794-795 and L798-799.
60. L800-803: "A BARE word ... is forced by T3 to be one of the two alternations, and a realised word's prefix-sum offsets are OPENINGS of `M`, so they fit inside the exposed set of every gear, in particular inside the corridor `E_35`." Stopped at L838: "**Nothing on record bounds `L_pad`.**"
61. L812-819: "never has more than 6 members, for every gear forever ... The mechanism is that a literal chain is an interleaved two-phase walk of period 70 mod 35." Stopped at L819-823.
62. L824-829: "**12 is the absolute ceiling over all Polignac configurations, for every gear, forever.**"; "gear 3 FILTERS the candidate list rather than breaking a run". No stop line.
63. L839-840: "A word of length `m` survives phase saturation at `M` iff it survives at the sub-machine `{g in M : g <= 2m+2}`." Stopped at L842-843.
64. L855-857: "the corridor `{5,7}` bounds exactly the pure-alternation family, and every other extension is refuted by the COVER half in its purest form -- an `F_J`-type statement about `M`'s blocked runs, not a teeth statement about `q'`." Stopped at L857-858 ("Not delivered").
65. L870-873: the class probability "is NOT `3/q'` ... because gap values pile up below the smallest legal letter and `p0 = 0` at seven of eight machines." No stop line.
66. L885-887: "`K` is nilpotent of index `k_max`, so `K*` is a finite sum, but **the identity names no truncation depth**".
67. L889-893: "Necessity `h = K* (x) R`; sufficiency because any super-solution dominates the star." Stopped at L897-899.
68. L900-905, L910-911: "Between two aligned runs there is exactly ONE surviving opening"; "So the two-gap statement at `M+q'` DESCENDS -- it is layer 0 of the same algebra one gear down". Stopped at L911-913: "the survivor system needs ONE MORE order of history".
69. L916-919: "Reading, and the reading is a labelled hypothesis: `2u'` is the smallest positive legal letter, so one more aligned link buys at most one small letter over the old two-gap maximum -- unless the link is padded, when it is worth a full `q'`." Stopped at L925-927 and L931-934.
70. L942-944: "Both `(g_L + w)` and `(w + g_R)` are 2-runs of `M`, so with NO hypothesis `g_L + w + g_R <= F_2(M) + min(g_L, g_R)`". Stopped at L947-949: "the padded half is the tight one".
71. L950-953: "The interior gaps of the record chain are exactly `+-2u' mod q'`, NEVER a multiple of `q'` (kills alternate teeth at the minimum stride) ... so a chain of `m` kills spends at least `(m-1)(q'-1)/3` columns on its interior." No stop line in the entry.
72. L963-964: "the middle opening of any two consecutive old gaps dies in exactly 2 of its `q'` lifts." Stopped at L965-966.
73. L973-975: "old gaps are mixed parity and `q'` is odd, so any gap parity has a tooth arrangement". No stop line.
74. L978-979: the attaining shape has "the machine's SMALLEST gaps interior (2,3,4,5,7) -- which the interior floor `>= 2u'` forbids exactly." No stop line.
75. L1012-1017: "**So `F(M+q')` is scan-free precisely when the record is carried at depth `L >= 3`**". Stopped at L1018: "named, not built".
76. L1023-1025: "Column `k` is struck iff some gear divides `6k-1` or `6k+1`, which is invariant under `k -> -k`. So the opening set is exactly closed under negation". No stop line.
77. L1027-1033: "only `c = +-1 mod P` preserves ADJACENCY". Stopped at L1033-1035.
78. L1036-1041: "`N` odd gives exactly ONE self-mirror run per depth ... `W_j(g)` is EVEN for every `g` of the wrong parity with no computation". No stop line.
79. L1045-1052: "`J` odd: its central middle is the antipodal gap, of length 1, and 1 is a legal letter only if `3 = +-1 mod q'`. `J` even `>= 4`: its two central middles are both `d_0`, and T3 forbids two equal nonzero classes ... \"at most one word-legal `J`-run exceeds the budget\" therefore proves there are NONE." Stopped at L1048-1049: "`J = 2` is the one depth needing a hypothesis, and there it is exactly `d_0 != F`."
80. L1053-1060: "A search that has found one maximiser is provably incomplete, and the partner's address is `P - k - s`." Stopped at L1060-1061: "No inequality on `Q*_J` or `F_J` follows."
81. L1062-1065: "`#occ(w) = #occ(reverse w)` exactly and realisability is reverse-invariant". No stop line.
82. L1072-1074: "By the mirror the two gaps around column 0 are `(d_0, d_0)`, so `F_2 >= 2 d_0` at every symmetric two-tooth sieve". No stop line here (see 92).
83. L1095-1098: "Downward exclusion of gears therefore halts at the first `q` with `q^2 - 2` prime (the **square gate**), and a gear is NEEDED iff it owns a pseudo-twin in the window -- droppability is transient." No stop line.
84. L1105-1108: "`F(q) < W(q) - q/6` forces an opening in the window **whatever the pattern does at `q^2`.**" and "if the budget inequality holds at every rung then ... `F/W <= 3/ln y < 1` for `y > 20`: an opening in every window, twins infinite." Stopped at L1116-1120.
85. L1167-1171: "Every composite below `q'^2` has a prime factor `<= p`. So inside the section `p -> q'` the gears `5..p` are EXACT ... and the new gear `q'` does nothing in its own section, its first strike being `q'^2`". No stop line in the entry (status "`[exact: forced]`"); the section before it ends at L1162-1163 with "nothing here is provable by the machine".
86. L1176-1180: "**a new twin is a column that no such scaled open word reaches on either side.**" Stopped at L1181-1183.
87. L1192-1195: "For the proof this says: killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and the vectors that land are the generic ones -- the kill would have to remove every class at once, not a pattern." The entry ends there.
88. L1216-1217: "the walk lands on an opening of `{5..q}`, and that opening IS a twin pair." Stopped at L1231-1233.
89. L1225-1227: "total hops equal the walk length in every walk -- an identity, since each traversed column is counted once, at the layer of its smallest blocking gap." No stop line.
90. L1246-1248: "under gears `7..Q` the open cycles are a fixed pattern of period `prod q` with `prod (q-6)` open cycles per period." Stopped at L1251-1253.
91. L1267-1276: the record law holds at every tooth-moved machine, "**So the counterfactual obstruction is an obstruction to BOUNDING `Q*_J`, not to the record law** ... Only the SIZE of `Q*_J` is arithmetic." Stopped at L2077-2079 (asymmetric family "NOT RUN").
92. L1300-1302: "`F_2 >= 2 d_0` always, so `F_2 <= F + q'` can fail by that self-mirror 2-run alone whenever `2 d_0 > F + q'`". Stopped at L1304-1306.
93. L1318-1320: "so its `L <= 2` there is decided by gears 5 and 7 ALONE -- and IS admissible at 19->23 `(8,15,8)`, where `L = 2` is a fact about the higher gears." Stopped at L1322-1326.
94. L1345-1349, L1352-1354: "A number `s* x m` in the tooth class is clean iff its cofactor `m`, smaller by the factor `s*`, is prime -- likelier than for a full-size number"; "**the real teeth of every gear sit exactly on the residue class where the relaxed machine's survivors are densest**". Stopped at L1355: "it explains the SIGN, not the size."
95. L1388-1393, L1395-1397: "padded letters step by `j q' mod 35` and `gcd(q',35) = 1`, so once `F/q'` is large the steps fill `Z_35` and the corridor acquires a cycle"; "The bare alphabet is two letters at every machine forever, which is exactly why `PSORD <= 5` is uniform and `L_bare` is capped while `L_pad` is not." (a stop for the corridor line)
96. L1405-1409: "`E_s < 1` cannot happen at fixed `s` until the exposure half has already killed the word. **A uniform bound on `L` needs the cover half at FULL depth (`2^{|Y|}` per word) on a candidate set that is itself unbounded in `M`.**" Stopped at L1410.
97. L1424-1426: "a potential that is a function of `k mod m` for a proper divisor `m` of the period forces `0 >= m`, because every class mod `m` contains a blocked column."
98. L1429-1431: "`sum_m |Shat(m)|/P = prod_q S_q/q` does not depend on `v_q`".
99. L1446-1449: "The tight rearrangement bound is `F + G_2 = 2F` (maximal gaps are mirror-paired), which is over budget from 19->23 on -- and since every unitary invariant of the machine is a function of the gap histogram, that is a THEOREM that the invariant route dies."
100. L1459-1466: "A gap of exactly `v` at machine `M` means `v-1` consecutive columns ALL struck with both endpoints spared. That is not a residue-marginal question about `v`, it is a covering-feasibility question about the gear set". Stopped at L1469-1470.
101. L1471-1477: "exposure is a CONJUNCTION so it factorises by CRT ... **The missing factor is exactly the dropped condition**". Stopped at L1478.
102. L1596-1599: "a `k`-run occupies at most 2 copies and exactly 1 unless every letter is padded, WHATEVER `k` is. The term that breaks the one-class argument is the minimal in-copy hit distance `s_min ~ q'/3`".
103. L1676-1678: "`F` is not a statistic of the order permutation at all (a permutation records order; `F` needs the metric)."
104. L1680-1681: "any rule carrying a bounded number of teeth per gear must under-block."
105. L1729-1731: "`R_J` is span-preserving, so the only object it adds is the quotient by an involution".
106. L1741-1743: "because `W_1(1)` is the only odd histogram entry and `1 = 1 mod p` for every `p`, `alpha_1(p)` is ODD at every gear, so the pole phase is unattainable at EVERY gear."
107. L1839-1841: "`k -> -k` swaps `omega_L/omega_R` and fixes `m`, so all mirror-augmented moments double and every ratio is invariant."
108. L1849-1850: "`p^2` is the excluded near edge, so the candidates are 1-3 columns each credited with probability `~1.7/ln p`, giving 75-80% zero."
109. L1871-1872: "it halts at the first `q` with `q^2 - 2` prime, because a gear's square is its first root kill."
110. L1902-1904: "the escape indicators for one prime come from a CYCLIC SHIFT of a fixed pattern, and cyclic-shift families are not negatively associated in general."
111. L1913-1915: "if `S` lies inside two residue classes mod `q_n` the last gear covers it alone; the induction must be SPREAD-AWARE."
112. L1956-1957: "pinning needs `q - 2 = 1`, which happens only at gear 3."
113. L2193-2195: "it does not iterate, because computing `F` two gears ahead needs the new gap WORD rather than its maximum; `add_gear` supplies the new histogram exactly but the ordering costs `A q` to materialise."

---

## Document 3: docs/proof-search/anchor-235.md, lines 1-550 (whole file)

Title (L1): "The anchor 2,3,5 line (the human's line of enquiry)". Header (L3-6): "Manager, round 29
(2026-09-02/03). Scripts in research/anchor235/ ... Everything here is computed; nothing is
pre-registered beyond the stated expectations, and the mis-steps are recorded in section 9." (the
corrections are in fact under the heading "## 10. Corrections on record", L540). Sections: 1 Why the
anchor is 2,3,5; 2 One gear over the anchor; 3 Clean end zones and their alignment; 4 Middle runs;
5 Cycles; 6 Slots; 7 The window question in this language; 8 What a new gear must do to lengthen the
worst run; 9 (D) as a statement about the old word alone, with 9a-9g; 10 Corrections on record.

### a. OBJECTS

1. Cycle `j` (L10-11): "the numbers 30j+11, 30j+13, 30j+17, 30j+19, 30j+29, 30j+31 - three whole twin slots 11|13, 17|19, 29|31 - i.e. slots k = 5j+2, 5j+3, 5j+5 (numbers 6k +- 1)".
2. Anchor-open slots and numbers (L12): "anchor-open slots = k mod 5 in {0, 2, 3}; anchor-open numbers = 1, 11, 13, 17, 19, 29 mod 30".
3. A gear's hits and their cycle index (L13-14): "gear q's hits = the anchor-open multiples q x m, m in 1..29 with q x m open, repeated every 30q; the cycle index of a hit n is (n - 11) div 30."
4. The anchor 30 (L18-24): "30 is the smallest anchor with untouched-cycle structure at every gear and the largest where that structure starts at the very next gear".
5. The four classes by `q mod 30` (L28-31): "q = +-1 : m = 1, 11, 13, 17, 19, 29 ... q = +-13 : m = 1, 7, 13, 17, 23, 29".
6. Clean end zone (L45-47): "the window +-h_q around every multiple of 30q, h_q = q for the classes +-1, +-11, +-13 and 7q for the class +-7".
7. Slot sharing classes (L60-63): "two gears share a slot in exactly 4 residue classes mod q x q' - two where both sit on the same number (multiples of q x q'), two where each takes one number of the slot (double kill)".
8. Section (L67): "Per section (q^2, q'^2), nothing from lower windows".
9. Untouched-cycle residue sets (L76-80): "Cycle j is untouched by gear q iff j mod q avoids six residues, ((q x m - 11) div 30) mod q over q's six m (five residues for q = 7)".
10. Open-cycle pattern (L82-83): "a fixed pattern of period prod q with prod (q - 6) open cycles per period".
11. Walk to the next open cycle (L91-93): "start at the cycle holding q^2, step j, test j mod q against the residue sets of every prime q <= sqrt(30j + 31), smallest first; no primality test anywhere."
12. Open slots and the slot walk (L108-110): "two forbidden residues per gear instead of six (the teeth +-u_q). Open slots under 7..Q: period prod q, prod (q - 2) x 3/5 per period, never zero."
13. The kernel's window (L117-119): "numbers (y, y^2], i.e. slots (q/6, W], W = (q'^2 - 1)/6) is the opening stretch of that pattern."
14. Full-period words in blocked-slot counts (L124-125): "the corpus F is these plus one".
15. (D) (L146): "(D) F(M + q') <= F(M) + q'".
16. Record decomposition (L155-157): "an old stretch of consecutive openings x_0 < ... < x_J with every interior opening killed by q' and both end openings surviving; kills = J - 1."
17. Section-9 conventions (L176-177): "F, F_2, F_3 are blocked-slot counts (corpus F minus 1); F_m is the largest sum of m consecutive gaps of the old word {5..q} minus 1; F' = F(M + q')."
18. Counterfactual teeth (L204): "Teeth {a, a + delta}: only delta matters".
19. 3-sparse stretch and `G_t` (L214-216): "a stretch of the old word in which every q'-window holds <= 2 openings (\"3-sparse\"). Let G_t(M, q') be the longest stretch in which every q'-window holds <= t openings (G_0 = F once F >= q')."
20. Counting criterion and q'-window criterion (L232-235): "min openings in an F + q' + 1 stretch against the two-progression capacity 2 ceil((F + q' + 1)/q')"; "some q'-window of every F + q' + 1 stretch holds >= 3 openings".
21. Covering form (L257-260): "F + 1 is the longest interval [0, L) that offsets (c_g) can cover with every i congruent to c_g or c_g + d_g (mod g) for some g; F_2 and F_3 allow one and two holes; G_2 allows at most two holes per q'-window."
22. Search instruments (L260-265, L359-360): "ea_cover.py is a genetic algorithm on the offset genome"; "ils_cover.py is best-response coordinate ascent with sideways moves and random kicks"; "memetic.py: the genetic algorithm with every child polished by the best-response sweep".
23. Hole-price model (L290-293): "the number of gaps >= L in one period falls like exp(-lambda L) with lambda between 0.46 and 0.69".
24. GP components (L300-302): "a_g = (u_g - s) mod g, b_g = (-u_g - s) mod g (distance from start s to gear g's next tooth)".
25. Walk `W(s)` and layered hop `H_g` (L306, L314-315): "W(s) (distance to the next opening)"; "H_g(s) = W_g(s) - W_{g-}(s), the hop the top gear adds at the lower walk's landing x".
26. Layered closure (L327-329): "W_g(s) = W_{g-}(s) + sum over hits of (1 + W_{g-}(landing + 1))".
27. Hit law, chain law, `d_g` (L371-374).
28. Chain depth (L380-386 table; L457-458): "D_g is the layer's chain depth (longest run of consecutive lower openings on the teeth)."
29. Survivors `S_g` of the record stretch (L397-398).
30. Nested residue formula (L452-455): "W_g(s) = W_M(s) + h1 (1 + W_M(x + 1)) + h1 h2 (1 + W_M(x1 + 1)) + ... (D_g terms)".
31. Gap-sequence form (L470-471): "Layer g's gap sequence is the lower gap sequence with consecutive gaps merged at every prefix sum = +-u_g (mod g)."
32. One-lower-period record computation (L480-481): "D_g = longest run of consecutive lower openings with residues in one set {r, r + d_g}; F_g+1 = max over such runs of (gap before) + (run span) + (gap after)."
33. Three exact forms of the walk (L498-502): nested, flat ("W(s) = min over the openings o of (o - s) mod P"), scan ("W(s) = sum_{j >= 1} prod_{i < j} B(s + i)").

### b. EXACT LAWS (statement, stated status)

1. L18-19: "a single gear q >= 7 hits 6 numbers per run of 30q and leaves q - 6 cycles untouched (2 for q = 7, two hits share a cycle)." Stated; checked per item 2.
2. L33-37: "Checked for every prime 11 <= q <= 5000: six distinct hit cycles, q - 6 untouched. Clean ends ... from q = 37 on, no exception above; exceptions below: 11, 13, 17, 19 both ends hit; 29, 31 first cycle hit (the gear's own prime q x 1); 7 and 23 clean at both ends."
3. L39-41: "Forced, no favourite slot type: ... every gear hits each slot type (11|13, 17|19, 29|31) exactly twice per run - once on the lower number, once on the upper."
4. L47-48: "Two zones drift by 30(q' - q) per period and realign exactly at 30qq'; a set of zones stacks exactly at 30 x prod q; the joint zone density is prod (2h_q / 30q)."
5. L50-53: end-zone alignment, "exact search over n in [1369, 10^7] - ZERO solutions. Closest calls: missing one gear's zone never past n = 1680 ..., missing two never past 2478, missing three never past 3550."
6. L58-59: "Hit points of two gears q, q' coincide only at multiples of q x q' (first 1517 = 37 x 41). Nine gears 37..71 below 300000: untouched numbers 50141 against prod (1 - 1/q) x anchor-open = 50165."
7. L60-65: "At slot level ... the sharing is exact ... 12/5 of these per q x q' are anchor-open; three gears share a slot only mod q x q' x q''. Tooth density sum 2/q over 7..47 is 1.257 against a blocked fraction 0.745: 0.512 of the teeth land on already-blocked slots, and that waste is entirely this rigid sharing."
8. L67-72: per section "to q = 5000: every section holds an aligned slot (a twin); minimum per section rises 2, 3, 6, 7, 19, 21, 42, 51, 68 ...; the longest blocked run ... grows like q^0.51 (fit q >= 100) ...; Aligned count = anchor-open x prod_{7<=g<=q}(1-2/g) x 0.66-1.0." Measured.
9. L76-89: the cycle rule; "Below 10^8: 156 such cycles ..., all on the rule and none off it; 15350 cycles with two of the three twin slots; 409142 with one; 2908685 with none."
10. L91-95: cycle walk "lands at j = 601, 601, 13075, 33411, 833056, 3390372, 333444712 (all six numbers prime, checked afterwards)".
11. L97-100: "1226 sections, 1088 with no open cycle, 121 with one, 16 with two, 1 with three".
12. L102: "for any finite gear set open cycles exist for ever (prod (q - 6) per period, CRT)."
13. L108-113: slot walk from `q^2`: seven landings listed, "All twins."
14. L124-136: full-period table for q = 7..23 (period, worst run, window W, open in window, run entering the window), "matching the ladder 7, 11, 18, 25, 34 exactly"; "144 runs >= W covering 2.3% of the period" at q = 17.
15. L137-140: "to q = 5000: at most 0.663 of the section, q = 137; first twin a median 18 slots past q^2, max 264 at q = 4637"; "The worst runs sit deep in the period in mirror pairs ..., never at the window".
16. L142-149: "F(q) < W(q) - q/6 forces a survivor in the window whatever the pattern does at q^2. Measured F/W = 0.25 flat from q = 5 to 53"; "(D) ... holds at every computable rung through 59 (203 against budget 204 at 53 -> 59)"; "If (D) holds at every rung then ... twins infinite."
17. L149-151: "The increment law is not generic (lateral.md 1699: violated in 5-40% of counterfactual tooth placements)".
18. L159-164: table of record decompositions at four rungs and 53 -> 59.
19. L171-172: "Extensions realised: +4, +7, +7, +9 against allowances 13, 17, 19, 23; +16 of 59 at 53 -> 59."
20. L180-189: decomposition table at rungs +7 .. +29; "All figures are exact over the full period, rungs {5}+7 through {5..23}+29 (P = 37182145)" (L177-178).
21. L193-195: "Lower side, forced with no computation: F' >= F_2(M). ... The best one-kill run equals F_2 at every rung."
22. L196-199: "Upper side: F' - F_2 = 1, 0, 0, 2, 0, 3, 4 against s_min = 2, 4, 4, 6, 6, 8, 10 - the increment law, over every kill chain, not only the record".
23. L200-202: "Interior gaps of the record chain are exactly +-2u' mod q', never a multiple of q' ... a chain of m kills spends at least (m - 1)(q' - 1)/3 slots on its interior."
24. L204-211: counterfactual teeth, "Over every delta = 1 .. (q' - 1)/2 at all eight rungs: (D) F' <= F + q' never fails (max over delta 4, 10, 15, 22, 27, 38, 49 against F + q' = 8, 15, 19, 27, 36, 47, 62; the real delta = 2u' is never the worst). The increment law with budget s_min(delta) = min(delta, q' - delta) fails only at small delta (rung 11: 1, 2; 13: 1; 17: 1, 5; 19: 1; 23: 2; 29: 2, 3, 4)."
25. L213-221: "F_2 <= F'(real teeth) <= max over delta F'(delta) <= G_2, and F_3 <= max over delta F'(delta)" (argument given in the text).
26. L224-229: table of `F, F_2, F_3, G_1, G_2, F + q'` and margin `F + q' - G_2 = 4, 5, 4, 9, 13` at rungs +13 .. +29.
27. L231-236: "At rung 29 the cap is exact: G_2 = F_3 = 49"; "Counting alone ... proves (D) at rungs 7, 11, 17, 19 and fails at 13, 23, 29; the q'-window criterion ... holds at all eight rungs, exactly 3 at 13, 17, 19, 29."
28. L241-243: "F_3(M) - F(M) <= q' ...; measured 3, 6, 9, 12, 10, 10, 16 against q' = 7 .. 29".
29. L245-248: "Record gaps are isolated ... F_2 - F = 2, 2, 4, 5, 7, 6, 5 against q' - s_min = 5, 7, 9, 11, 13, 15, 19."
30. L262-275: search results past rung 29, "Everything below is therefore a lower bound (exact corpus F in brackets)"; table for {5..29} .. {5..53}.
31. L277-281: "The sufficient criterion G_2 <= F + q' fails from rung 47 (152 > 149, 174 > 170)"; "The necessary condition F_3 - F <= q' holds everywhere, ratios 0.71, 0.73, 0.22, 0.44, 0.43, 0.51, 0.27."
32. L283-288: tooth spacing at rungs 41 -> 43, 43 -> 47, 47 -> 53: "No delta approaches F + q' at any of the three rungs; the real spacing is never the worst one."
33. L290-295: hole-price prediction against measurement; "Heuristic, not a proof."
34. L306-312: GP direct target "plateaus at 55.6% (baseline \"always 0\" is 29.7%)".
35. L314-325: GP layered target "at 90.8% (92.2% on the unseen rung)"; "the fraction of starts with no hit is exactly 1 - 2/g (0.8182, 0.8462, 0.8824, 0.8947, 0.9130 at g = 11, 13, 17, 19, 23)".
36. L338-342: "H = hit0 (hit0 + L1), i.e. 1 + W_{g-}(x + 1) on a hit, at 99.80% exact (99.66% on the unseen rung)".
37. L348-354: 667 layered walks, "every landing is a twin prime pair; walk length median 19, maximum 265 at q = 4637"; "Total hops equal the walk length in every walk. That is an identity"; "gear 5: 7564 of 18743 hops = 0.404 against 2/5; gear 7: 0.175 against 0.171; gears <= 13 make 71%".
38. L359-362: memetic search "reaches F = 99, 99, 100 at {5..43} (exact 102) and 114, 114, 116 at {5..47} (exact 117)".
39. L371-388: hit law and chain law with the chain table; "The law holds without exception (every realised double-hit gap is in its class)." Scope "Over the full period of every machine {5..23}".
40. L400-410: survivor tables of the record stretch against random stretches, {5..11} .. {5..23}.
41. L418-424: top-layer residues of each record stretch.
42. L431-438: "P(x + 1 open | x is a g-hit) = P(open) x g / (g - 2), measured 0.2342 = 0.2139 x 23/21 at {5..23} for g = 23, 0.2390 for g = 19 ..., 0.2994 for g = 7 ..., all exact to four places."
43. L446-461: nested formula; "the capped formula equals the true walk at every slot of the full period for {5,7}, {5..11}, {5..13}, {5..17}, {5..19} (periods 35 to 1616615; all exact)."
44. L463-465: size "prod (1 + D_g) bottom evaluations: 3, 6, 18, 54, 162, 648, 1944 for the machines up to {5..29}."
45. L470-478: gap-sequence form, "deletes exactly 2/g of the lower openings (6 of 21, 30 of 165, 270 of 1755, 2970 of 25245, 44550 of 423225 - exact, not approximate), leaves prod (g - 2) gaps per period"; "the g copies of the lower period ... realise every deletion phase r in Z_g exactly once".
46. L483-486: "chain_depth.py computes both on one lower period: F = 4, 6, 10, 17, 24, 33, 42 for {5..7} through {5..29}, all equal to the corpus, the last from 7952175 lower openings instead of a 6.5e9-slot period (819 times smaller ...)".
47. L498-504: static sizes of the three exact forms at {5..19}: 162, 378675, and "F + 1 = 25 terms of pi(q) = 6 gear tests".
48. L506-514: lazy cost "exactly 1 + (crossed slots not on 5's teeth) bottom evaluations - checked at every slot of every machine to {5..19}"; means 1.37 .. 2.36, maxima 3, 4, 7, 11, 15.
49. L516-524: GP simplification "327 -> 65 nodes in 1253 generations, exact on all 35 slots".
50. L526-529: per-layer hop forms "hit0 (L1 + hit1 L2) at layers 13 and 19 (exact on the full periods 5005 and 1616615) and hit0 (L1 + hit1 (L2 + hit2 L3)) at 23 (exact on 37182145)".

### c. UNEXPLAINED REGULARITIES

1. L35-36: "Clean ends (first and last cycle of the run untouched) from q = 37 on, no exception above" (to 5000).
2. L59: "untouched numbers 50141 against prod (1 - 1/q) x anchor-open = 50165."
3. L67-72: "every section holds an aligned slot (a twin)"; minima rising; run "grows like q^0.51"; the factor "0.66-1.0".
4. L87-89: "Survivors split 78/78 between j = 0 and j = 6 mod 7. Rate: 0.56-0.63 x the sieve density sum".
5. L95: "Gear 7 makes ~71% of the rejections, 7 + 11 + 13 ~93%."
6. L98-100: "longest dry stretch 50 sections (q = 7079..7549); position inside a section uniform (quartiles 0.24, 0.48, 0.74)."
7. L110-113: every slot-walk landing from `q^2` a twin (seven starts); L349: "every landing is a twin prime pair" (667 walks).
8. L137-140: "the run the pattern has AT q^2/6 is short (to q = 5000: at most 0.663 of the section ...)"; "The worst runs sit deep in the period in mirror pairs ..., never at the window".
9. L143: "Measured F/W = 0.25 flat from q = 5 to 53".
10. L146-147: (D) "holds at every computable rung through 59 (203 against budget 204 at 53 -> 59)."
11. L168-169: "old gaps are mixed parity (odd slightly ahead: 69/66, 793/692, 12193/10082, 210051/168624)".
12. L196: "F' - F_2 = 1, 0, 0, 2, 0, 3, 4 against s_min = 2, 4, 4, 6, 6, 8, 10".
13. L206-208, L287-288: "(D) F' <= F + q' never fails" over every delta at all eight rungs; "the real delta = 2u' is never the worst"; past rung 41 "No delta approaches F + q' at any of the three rungs; the real spacing is never the worst one."
14. L208-209: the increment law "fails only at small delta (rung 11: 1, 2; 13: 1; 17: 1, 5; 19: 1; 23: 2; 29: 2, 3, 4)."
15. L224-229: `G_2 = F_3` at rungs +13, +17, +29 (15, 22, 49) and margins 4, 5, 4, 9, 13.
16. L234-236: "the q'-window criterion ... holds at all eight rungs, exactly 3 at 13, 17, 19, 29."
17. L242-243, L280-281: `F_3 - F` "about half of q' with no clear trend (0.43, 0.55, 0.69, 0.71, 0.53, 0.43, 0.55)"; past rung 29 "ratios 0.71, 0.73, 0.22, 0.44, 0.43, 0.51, 0.27."
18. L245-249: "the neighbours of every record gap are (1,2) at {5,7}; ... <= 7 at {5..29}"; "This is the part with no teeth in it at all: why a record-size gap of a CRT word has only small neighbours."
19. L290-294: gap tail "falls like exp(-lambda L)"; predictions 2.6, 3.9, 6.2, 6.6, 6.2 against 4, 5, 7, 6, 5.
20. L323-325: "one hit 18%, 15%, 11%, 10%, 8.6%, two hits 0.2-0.3%, three hits essentially never"; "Given one hit the hop is ... 1 (11-26%), 2 (27-54%), 3, 5, up to the lower record."
21. L353-354: "Hops by gear come out at the density rates".
22. L362-363: "The record covers past rung 41 sit in narrow optima that neither crossover nor local sweeps reach reliably".
23. L380-390: realised double-hit gaps equal the whole admissible list at layers 7, 13, 17, 19, 23, and "Layer 11 never hops twice: the only admissible gap 4 is never presented at a hit".
24. L407-411: "At the bottom layers the record stretch is an ordinary stretch ...; the record is made at the top three or four layers"; "The three longest gaps of every machine share the same profile to within one survivor."
25. L428-429: "The records of {5..13} through {5..19} start at slots 123, 118, 111 (numbers about 670-740), i.e. right after 19^2 the periodic word already shows its record."
26. L509-512: lazy-cost means "1.37, 1.61, 1.87, 2.11, 2.36" and maxima "3, 4, 7, 11, 15".
27. L520-521: "at {5,7} a chain of two hits happens on one tooth of 7 only".

### d. OWNER'S WORDS

The document names the human seven times. None of the seven is a verbatim quotation; each is the
manager's report of what the human asked, said or ruled.

1. L1: "The anchor 2,3,5 line (the human's line of enquiry)". Followed through: the whole document (sections 1-9g). What happened: anchor 30 structure (sections 1-5), slot walk landing on twins (section 6), window read in this language (section 7), record decomposition and the teeth-free forms (sections 8-9), search and closed-form attempts (9a-9g).
2. L299-300: "The human asked for a genetic algorithm hunting a closed form for the walk, in the machine's own parts." Followed through: `gp_walk.py` (L300-304). What happened: direct target "plateaus at 55.6% ... never learns any W >= 2. Nothing in the function set expresses the chain of hits" (L306-312); layered target "H = 0 if a_g(x) b_g(x) != 0 else 2 at 90.8%" (L317-319); "A closed form for W_g would need a closed form for W_{g-} at the shifted landings; none has been found" (L332-333); with the lower walk as a primitive "H = hit0 (hit0 + L1) ... at 99.80% exact" (L338-341); 9g: "Below the scan ... none is known here and none was found" (L536-538). Genetic search was also run on covers (9a `ea_cover.py`, L260-262: "stalls on larger machines") and as a memetic search (L359-361: "no better than plain ILS").
3. L353-355: "Hops by gear come out at the density rates ..., but a rate measures and decides nothing (the human's point); the laws that decide the hops are in 9d." Followed through: section 9d.
4. L368-369: "The human's rule: a law defines behaviour, a density measures it. Two laws decide every hop, and one of them fixes the recursion depth per layer exactly." Followed through: hit law and chain law with the chain table (L371-386). What happened: "The law holds without exception" (L388); "This is the closed form of one layer: the hop of gear g is decided by the residues mod g of the lower gaps following the landing, nothing else" (L393-395).
5. L431: "Either side of a hit (the human's question)". Followed through: the exact formula "P(x + 1 open | x is a g-hit) = P(open) x g / (g - 2)" (L435), measured to four places (L437-438). What happened: "So \"one side of a hit is open\" is true for that gear only; it is not a way to find openings" (L441-442).
6. L470: "Gap-sequence form (the run-level meta-sieve the human described)." Followed through: L470-486. What happened: deletion of "exactly 2/g of the lower openings"; record computed on one lower period, "F = 4, 6, 10, 17, 24, 33, 42 ..., all equal to the corpus ... (819 times smaller ...)"; then "This is where the closed form stops being a formula and becomes a scan" (L486-489).
7. L542-543: "First anchor pass appended \"the real machine grows, untouched happens exactly once\" - the human said this overstepped the line of enquiry; withdrawn, memory saved." Followed through: withdrawn.

Quoted phrases with no attribution in the text: L166 "\"Both sides of a stretch\" is the two-kill case"; L441-442 "\"one side of a hit is open\"".

The manager's own pre-registrations (not the human's): L5-6 "nothing is pre-registered beyond the stated expectations"; L493-496 "(P1) ... (50%); (P2) ... (confident); (P3) ... (medium). Scored below." Scores: L523-524 "P1 half right"; L529 "P2 holds within the search"; L531 "P3 not tested by this run"; L508-509 "my pre-registered count W(s) + 1 was wrong by the gear-5 hops".

### e. CLOSINGS

1. L19-22, reasons given for the choice of anchor: "Anchor 210 has 48 open numbers per cycle: a gear hits 48 cycles per run and nothing is untouched until q > 48. Anchor 6 has 2 opens per cycle but the cycles are single slots, no structure to see."
2. L50-54, (i) with (iv) wording: "exact search over n in [1369, 10^7] - ZERO solutions ... Expected fraction 3.1e-2 with 2 gears, 3.8e-14 with 15. The end zones alone are too narrow to ever line up; the ratio is the explanation, the exact search is the evidence."
3. L71-72, the per-section paragraph ends on a count formula and nothing follows: "Aligned count = anchor-open x prod_{7<=g<=q}(1-2/g) x 0.66-1.0." ((iv) by form; no closing sentence)
4. L88-89, (iii)/(iv): "Rate: 0.56-0.63 x the sieve density sum over 10^6..10^8, i.e. the prime-sextuplet rate ~ 1/ln^6."
5. L97-100, (i): "1226 sections, 1088 with no open cycle ... The section is not the natural unit for whole cycles."
6. L102-104, (iii): "For the growing gear set the question is the Hardy-Littlewood sextuplet conjecture for the pattern p, p+2, p+6, p+8, p+18, p+20 - open, stronger than twin primes."
7. L119-122, (iii): "the section-only statement \"a twin in every (q^2, q'^2)\" is STRONGER than the twin conjecture (a dead section is a twin gap >= 4 sqrt(x), word-tree.md 268), and the kernel needs only one survivor anywhere in (q, q'^2)."
8. L135-137, (i): "The worst run of the pattern is longer than the current section already at q = 17 (17 against 12 ...), and F(59) = 161 against a section of 40. So existence in the section is positional".
9. L149-151, (i): "The increment law is not generic (lateral.md 1699: violated in 5-40% of counterfactual tooth placements) - a property of the real teeth +-6^{-1} mod q, so a proof must use the machine." Narrowed at L209-211: "So the \"not generic\" verdict of section 7 is about the increment law; (D) itself is teeth-free on every computed rung."
10. L168-171, (ii) with data: "Parity is not a constraint ... The obstacle is arithmetic mod q', never parity."
11. L232-234, (i), a counting argument closed by instances: "Counting alone (mincount.py ...) proves (D) at rungs 7, 11, 17, 19 and fails at 13, 23, 29".
12. L251-253, conditional stop and reach: "Caveat on record: if F_3 - F ever crosses q' the delta-uniform route dies and only the real delta = 2u' remains; extending F_3 and G_2 past rung 29 needs the ladder's stratified dictionary (the full period is too large)."
13. L262, (i): `ea_cover.py` "stalls on larger machines (F 69 against 87 at {5..37})."
14. L277-280, (i): "The sufficient criterion G_2 <= F + q' fails from rung 47 (152 > 149, 174 > 170). The stretches that beat it are not two-progression patterns (holes at 10, 12, 64, 69, 125, 129 in the 152-stretch), so (D) itself is untouched; the 3-sparse relaxation is simply too loose past 43." (The 152 and 174 are search lower bounds, L265.)
15. L288: "Lower bounds can confirm survival, not refute it."
16. L295, (iv) by form, labelled: "Holes buy logarithmic length; q' grows linearly. Heuristic, not a proof."
17. L311-312, (i): "it rediscovers \"W = 1 exactly when some gear hits s and the next slot is open\" and never learns any W >= 2. Nothing in the function set expresses the chain of hits."
18. L331-336, not found: "the residual the search cannot express is the lower walk itself. A closed form for W_g would need a closed form for W_{g-} at the shifted landings; none has been found. ... the searched function set, which contains every arithmetic and comparison operation used elsewhere in this document, does not close it."
19. L343-344: "Whatever a closed form for the walk is, the search finds nothing in the components beyond \"hit or not\" once the lower walk is given."
20. L351-355, (iv), on the human's point: "That is an identity, not a discovery ... Hops by gear come out at the density rates ..., but a rate measures and decides nothing (the human's point)".
21. L356-357: "The walk is closed, in this sense, by recursion of depth pi(q); what has not been found is a formula that collapses the recursion."
22. L359-362, (i): memetic search "no better than plain ILS."
23. L425-427: "The pattern does not repeat from rung to rung in any form found here; what repeats is the shape of section 9d".
24. L438-442, (i): "Knowing one gear's hit buys the factor g/(g - 2) and nothing else ... So \"one side of a hit is open\" is true for that gear only; it is not a way to find openings."
25. L463-468: "That is exponential in the number of layers (about 3^layers), not polynomial, and D_g does not stay at 2 (D_23 = 3). This is the honest size of the collapse found here ... No cross-layer cancellation was found that shortens it; none is claimed absent."
26. L486-489: "This is where the closed form stops being a formula and becomes a scan: the deletion phase is a single residue test, but which run of lower openings falls into a two-class set is a property of the whole lower opening sequence mod g, and the lower sequence is itself the same construction one layer down."
27. L502-504: the scan form "is the definition written as arithmetic and needs F + 1 as its term bound, which is the unknown."
28. L508-509, (i), correction: "my pre-registered count W(s) + 1 was wrong by the gear-5 hops, which W_5 absorbs."
29. L522-524, (i): "From random trees (no seed) the best in 1500 generations is 27/35 exact with 9 nodes ... never exact. P1 half right: smaller exists (5 times smaller), not under 25 nodes, and not found from scratch."
30. L536-538: "Below the scan, a form would have to compute the first integer outside a union of 2 pi(q) arithmetic progressions from the pi(q) residues of s alone; none is known here and none was found."
31. L542-543, closed on the human's instruction, no refuting instance: "\"the real machine grows, untouched happens exactly once\" - the human said this overstepped the line of enquiry; withdrawn, memory saved."
32. L544-548, (i), correction: "Cycle boundary: ... the prime check flagged 155 \"violations\" that were real primes. Fixed to the convention above; zero exceptions".
33. L549-550, (iii): "\"Every section holds an aligned slot is the twin prime conjecture\" - overstated: it is stronger (section 7)."

### f. LOOSE ENDS

1. L238-243: "What must be proved for every rung, both about the CRT word {5..q} only: sufficient: G_2(M, q') <= F(M) + q' ...; necessary for the delta-uniform form: F_3(M) - F(M) <= q'". The sufficient form is reported failing from rung 47 (L277); the necessary form "holds everywhere" on search lower bounds (L280) and is not taken further.
2. L206-211, L287-288: "(D) itself is teeth-free on every computed rung"; "No delta approaches F + q' at any of the three rungs". The delta-uniform statement `max over delta F'(delta) <= F + q'` is observed and nothing later picks it up.
3. L248-249: "This is the part with no teeth in it at all: why a record-size gap of a CRT word has only small neighbours."
4. L251-253: "extending F_3 and G_2 past rung 29 needs the ladder's stratified dictionary (the full period is too large)." Section 9a gives search lower bounds only ("Everything below is therefore a lower bound", L265).
5. L286-287: "real delta = 18 gives 129 (exact 144; the search is weak here)."
6. L295: "Heuristic, not a proof."
7. L332-333: "A closed form for W_g would need a closed form for W_{g-} at the shifted landings; none has been found."
8. L356-357: "what has not been found is a formula that collapses the recursion."
9. L363-364: "the F_2, F_3, G_2 entries at rungs 47 and 53 in the table above are probably a few slots low."
10. L389-390: "Layer 11 never hops twice: the only admissible gap 4 is never presented at a hit" (no reason given, not returned to).
11. L391-393: "the depth grows with the number of admissible gaps, i.e. with F_{g-} / g" (not taken further).
12. L428-429: "right after 19^2 the periodic word already shows its record." (not returned to)
13. L467-468: "No cross-layer cancellation was found that shortens it; none is claimed absent."
14. L529-531: "not a proof of minimality for any other primitive set".
15. L531-532: "P3 not tested by this run: hit_i were free primitives, cheaper than the residue tests that would replace them, so the GP had no reason to rediscover the chain law."
16. L536-538: "none is known here and none was found."
17. L102-104: the sextuplet question "open, stronger than twin primes."
18. L242-243: "about half of q' with no clear trend".

### g. CONSTRUCTION ARGUMENTS (and the line where each stopped)

1. L18-24: "The anchor 30 has 6 open numbers per cycle, so a single gear q >= 7 hits 6 numbers per run of 30q and leaves q - 6 cycles untouched ... So 30 is the smallest anchor with untouched-cycle structure at every gear and the largest where that structure starts at the very next gear". No stop line.
2. L39-41: "q x m runs over the six residues 1, 11, 13, 17, 19, 29 mod 30 exactly once, so every gear hits each slot type ... exactly twice per run". Stopped at L41: "The class only fixes WHERE in the run."
3. L45-48: end zones "drift by 30(q' - q) per period and realign exactly at 30qq'; a set of zones stacks exactly at 30 x prod q". Stopped at L50-54: "ZERO solutions ... The end zones alone are too narrow to ever line up".
4. L58-65: "Hit points of two gears q, q' coincide only at multiples of q x q'"; "gear q hits k = +-u_q mod q, so two gears share a slot in exactly 4 residue classes mod q x q'"; "0.512 of the teeth land on already-blocked slots, and that waste is entirely this rigid sharing." Stopped at L71-72 (the aligned-count formula).
5. L76-85: "Cycle j is untouched by gear q iff j mod q avoids six residues"; "A cycle open under every gear q <= sqrt(30j + 31) has all six numbers prime." Stopped at L100 ("The section is not the natural unit for whole cycles") and L102-104 (sextuplet conjecture).
6. L108-109: "two forbidden residues per gear instead of six ... prod (q - 2) x 3/5 per period, never zero." Stopped at L135-137: "existence in the section is positional".
7. L117-119: "At gear q the gears in play are 7..q, their untouched slots are a known periodic pattern, and the kernel's window ... is the opening stretch of that pattern." Stopped at L119-122.
8. L142-149: "F(q) < W(q) - q/6 forces a survivor in the window whatever the pattern does at q^2"; "If (D) holds at every rung then F(y) <= sum_{q<=y} q ~ y^2 / (2 ln y) against W ~ y^2 / 6, so F/W <= 3 / ln y < 1 for y > 20, a survivor in every window, twins infinite." Stopped at L149-151: "so a proof must use the machine."
9. L155-157: "The new record of machine M + q' is an old stretch ... with every interior opening killed by q' and both end openings surviving; kills = J - 1. Consecutive kills differ by 0 (same tooth) or +-2u' (opposite teeth) mod q'". Stopped at L171: "The obstacle is arithmetic mod q', never parity."
10. L166-171: "the two openings bordering a big old gap both sit on teeth - same tooth when the gap is a multiple of q' (118 = 2 x 59), opposite teeth when it is +-2u' mod q'"; "since q' is odd the two opposite-tooth differences 2u' mod q' and q' - 2u' have opposite parity, so any gap parity has a tooth arrangement." Same stop, L171.
11. L193-195: "The middle opening of any two consecutive old gaps dies in exactly 2 of its q' lifts; the ends survive (run = both gaps) or die too (run longer)." Stopped at L196 (the upper side is measured, not derived).
12. L200-202: "kills alternate teeth at the minimum stride. Since 3 x 2u' = 1 mod q', s_min = (q' +- 1)/3, so a chain of m kills spends at least (m - 1)(q' - 1)/3 slots on its interior." No stop line.
13. L204-205: "only delta matters, because the lifts jP run over every residue mod q', so shifting both teeth relabels the lifts." No stop line.
14. L213-221: "Two teeth are two step-q' progressions, so within any q' consecutive slots they kill at most 2 openings. Hence a run of the new word is a stretch of the old word in which every q'-window holds <= 2 openings (\"3-sparse\")"; "three consecutive gaps d_0, d_1, d_2 - take delta = d_1 mod q' and kill both middle openings". Stopped at L251-253 (caveat) and L277-280: "The sufficient criterion G_2 <= F + q' fails from rung 47 ... the 3-sparse relaxation is simply too loose past 43."
15. L232-234: two-progression capacity counting. Stopped at L234: "fails at 13, 23, 29".
16. L290-295: "each allowed hole multiplies the number of admissible configurations by about the number of hole positions, so it buys about ln(F)/lambda slots". Stopped at L295: "Heuristic, not a proof."
17. L319-321, L327-333: "the hop is zero unless the top gear hits the landing, and then it is the lower word's walk again from x + 1"; "W_g(s) = W_{g-}(s) + sum over hits of (1 + W_{g-}(landing + 1)), with at most a handful of hits". Stopped at L331-333: "the residual the search cannot express is the lower walk itself ... none has been found."
18. L351-353: "each traversed slot is counted once, at the layer of its smallest blocking gear." Stopped at L356-357.
19. L371-377: "the two teeth are d_g apart, so two hits on the same tooth differ by a multiple of g and hits on different teeth by +-d_g. Since a lower gap is at most F_{g-} + 1, the lower gap sizes that can carry a second hop at layer g are the short list {d_g, g - d_g, g, g + d_g, 2g - d_g, ...} cut at F_{g-} + 1, and the hop chain of g from x is exactly the maximal run of consecutive lower gaps after x lying in those classes." Stopped at L391-395: "the depth grows with the number of admissible gaps, i.e. with F_{g-} / g ... the hop of gear g is decided by the residues mod g of the lower gaps following the landing, nothing else."
20. L411-414: "So the behaviour that defines a record is: an ordinary lower stretch whose last few survivors sit exactly on the teeth of the last few gears". Stopped at L425-427: "The pattern does not repeat from rung to rung in any form found here".
21. L431-435: "the neighbour of a g-hit is g-free (the two teeth are d_g apart and d_g is never 1), and the other gears do not see g at all, so exactly P(x + 1 open | x is a g-hit) = P(open) x g / (g - 2)". Stopped at L438-442.
22. L440-441: "openings repel, since k and k + 1 must both miss every gear's tooth pair". No stop line.
23. L451-461: "So the walk IS a closed nested residue expression of bounded depth per layer, built from the listed interactions only." Stopped at L463-468: "each layer multiplies the expression by 1 + D_g, because a hop on layer g re-enters the whole lower machine at the new landing. No cross-layer cancellation was found".
24. L474-478: "Because P_M is invertible mod g, the g copies of the lower period inside the full period realise every deletion phase r in Z_g exactly once ..., each phase deleting the lower openings with residue r or r + d_g. Hence the layer needs the lower opening residues mod g once, not the full period". Stopped at L486-489: "This is where the closed form stops being a formula and becomes a scan".
25. L506-514: "Entered lazily ..., the nested form costs at slot s exactly 1 + (crossed slots not on 5's teeth) bottom evaluations ... So the exponential static size is not a cost". Stopped at L536-538.
26. L520-521: "at {5,7} a chain of two hits happens on one tooth of 7 only, so the second term tests eq(x mod 7, 6) alone." No stop line.

LANE 35 COMPLETE
