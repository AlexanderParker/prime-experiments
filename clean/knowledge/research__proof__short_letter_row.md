# research/proof/short_letter_row.md

## Objects

1. Machines and rung (L26): "Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; a **rung** is `(M, q')` with `q'` the incoming gear."
2. `F(M)`, `F_2(M)` (L27-28): "Gaps are cyclic over the full period, `F(M)` the largest, `F_2(M)` the largest sum of two adjacent gaps."
3. Letters (L28-30): "`a_L = min(2u_{q'} mod q', q' - 2u_{q'} mod q')` and `b_L = q' - a_L` (file 05 T1), and `3 a_L = q' -+ 1`."
4. The dictionary (L32-34): "`D[a][v]` = the number of positions of the period at which a gap of size `a` is immediately followed by a gap of size `v`; `Dict_2(M) = { (a,v) : D[a][v] > 0 }`".
5. Row and row maximum (L38-39): "`R(v) := { a : (a, v) in Dict_2(M) or (v, a) in Dict_2(M) }` (the sizes that ever sit next to a v-gap)", "`r(v) := max R(v)`, 0 if empty".
6. Short-letter row, long-letter row, padded row (L42-43): "`R(a_L)`", "`R(b_L)`", "`R(q')`".
7. `a_hasM` (L12): "`a_hasM = max { a : (a, a_L) in Dict_2(M) }`".
8. The deficit (L47): "`d(v) := min( F(M), F_2(M) - v ) - r(v) >= 0`".
9. The endpoint cost (L55-57): "`c_p(v) := | T_p union (T_p - v) |` in {2, 3, 4}", "the number of residues mod `p` forbidden to the left end of a `v`-gap".
10. `Leg(v)` (L61-65): "`{ p prime >= 5 : c_p(v) <= 3 } = { p : p | v (3v-1) (3v+1) }`"; "the gears that can **close an entire `v`-gap**, i.e. carry it as an interior piece of a fusion".
11. `C_5(a, v)` / `C_p(a, v)` (L331, L520): "`|T_5 u (T_5 - a) u (T_5 - a - v)|` for the number of gear-5 classes the whole three-opening configuration costs".
12. The pair filter (L262-269): the 6 impossible classes `(a mod 5, v mod 5)`.
13. The local contrast (L294): "`delta(v) = r(v) - (r(v-1) + r(v+1))/2`, which cancels any smooth decline".
14. `r5(v)` (L312-313): "the largest realised `a <= min(F, F_2 - v)` in a gear-5-allowed class".
15. Residue-explained and unexplained parts of the deficit (L318-322).
16. Holes of a row (L111, L414): "Realised sizes below `r(a_L)` that are absent from the row".
17. `G(v)` (L439): "`G(v) := v + r(v)`, the longest span of two adjacent gaps one of which has size `v`".
18. Closer (L348-349): a gear that "can strike both ends of a gap of size `v` in one copy".
19. Striker census and striker map (L337-344, L377-385): which gears block each interior column; "sole-striker columns".
20. The LP vehicle (L117-119, L273-275, L532-537): "`two_gap_geometry(W, a)` prescribes the three openings `0, a, W`, `decide_star` returns an exact rational Farkas certificate or an exact in-polytope witness"; held gears; `RelaxStar` `dead` clause.
21. Twin rungs (L113, L394-397): rungs "where `q' - 2` is prime and in `M`"; rungs with `q' + 2` prime.
22. The residual band (L595-601): the sizes between the deep-chain cap and the top of the gate, e.g. "`[15, 35]`".

## Laws, each with its status

1. Instrument ladders (L176-177): "`F = 2, 5, 7, 11, 18, 25, 34, 43, 58` and `F_2 = 4, 7, 11, 16, 25, 31, 39, 55, 68` at `M_0 .. M_8`". Status: gate passed.
2. `D = D^T` (L178-179, L750): "9 of 9 machines | mirror `k -> P - k` + verified".
3. The row (L179, L191-201): "`r(a_L) = 2, 0, 3, 7, 12, 20, 25, 35`" at rungs 5->7 .. 29->31, and 46 at rung 31->37. Status: exact, full periods.
4. Endpoint cost closed form (L57-59, L183-185, L748): "`c_p(v) = 2` iff `p | v`; `c_p(v) = 3` iff `p | 3v - 1` or `p | 3v + 1` ...; `c_p(v) = 4` otherwise"; "1800 of 1800 `(gear, size)` cells | proved (file 05 (C)) + verified".
5. Free caps (L45, L753): "`r(v) <= F(M)` trivially and `r(v) <= F_2(M) - v` by the definition of `F_2`"; "`r(a_L) <= F_2(M) - a_L` | 9 of 9 rungs | proved (parent 3.2), cited".
6. THE PAIR FILTER (L262-269, L746-747): "(proved here; exact and machine-independent)"; "exactly **6 of the 25 pairs `(a mod 5, v mod 5)` are impossible** -- `(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)`"; forbidden neighbour classes "**`c_5(v) - 2`**"; "0 of 872 pairs ... lies in a forbidden class" (7 machines to `{5..23}`).
7. The letter's gear-5 class (L277-279): "`c_5(a_L) = 2` iff `5 | a_L`, and `= 3` iff ... `5 | q' -+ 2` (never `5 | q'`). Measured `c_5(a_L) = 3, 4, 4, 4, 4, 3, 2, 2, 3` at the nine rungs". Status: derived from `3 a_L = q' -+ 1`.
8. Row-height separation (L282-289, L751): "Every `c_5 = 4` rung is at or below 0.667; every `c_5 <= 3` rung is at or above 0.735." Status: measured, 9 of 9 rungs.
9. Ratio (L206-210): "`r(a_L)/F = 1.000, 0.000, 0.429, 0.636, 0.667, 0.800, 0.735, 0.814, 0.793`"; `r(a_L) <= 0.85 F` holds at 8 of 9 rungs. Status: measured.
10. Local contrast (L296-310): ordered `c_5 = 2 > 3 > 4` at 6 of 7 machines; exception `{5..17}` "(2 and 3 inverted)". Status: measured.
11. `r(v) <= r5(v)` (L313): "is proved". Deficit split (L318-322): residue-explained 0, 1, 0, 3, 0, 0, 0, 1; unexplained 0, 3, 3, 3, 3, 4, 8, 9 at rungs 7..37. Status: measured.
12. Minimum of `C_5` (L332-334): "The maximising `a` attains the MINIMUM of `C_5(., a_L)` over the admissible `a` at **7 of 8 rungs** (all but 31->37)". Status: measured, 1 exception.
13. Extremal cell (L334-344): rung 23->29, `(25, 10)` at `x_0 = 4,731,515`, "`x_0 = x_1 = x_2 = 0 (mod 5)`", `C_5 = 2`; "every gear of `M` used and gear 5 carrying 10 of the 33 blocked columns". Status: one instance.
14. THE CLOSER LAW (L348-354, L749): "(proved here)"; "**the only gears that can close an `a_L`-gap of `M` are `q'` itself, and `q' + 2` when `q' = 2 (mod 3)` and `q' + 2` is prime.**" Verified 9 of 9 rungs (L356-372).
15. Gear 5 inside a 10-gap (L387-390, L755): "gear 5 blocks exactly `4 = 2 x 2` of every 10-gap's 9 interior columns at every single occurrence (973,480 = 4 x 243,370), which is forced". Status: forced + verified, 243,370 of 243,370.
16. Twin structure (L399-404): "**No separation whatsoever**" in row height between twin-below, twin-above and neither. Status: measured, 9 rungs.
17. Holes (L425-435): "**Every hole the filter predicts is observed, 8 of 8 rungs, and there are 0 to 2 extras per rung.**" Status: measured.
18. THE PINNED LETTER (L453-454, L752): "(measured; 8 of 8 rungs, one of them out of sample). `F(M) <= a_L + r(a_L) <= F(M) + 3`"; `G(a_L) - F = +2, 0, +2, 0, +3, +1, +2, 0` (L446). "It is measured, open." (L473).
19. Not a general-size property (L459-460): "`G(v) > F + 3` at 23 of 41 sizes at m29 and 28 of 55 at m31, and `G` reaches `F_2` at `v = 20, 25, 30, 35` at m29".
20. `d(v) = 0` fractions (L239-241): "2/2, 3/4, 4/7, 3/10, 6/17, 5/23, 4/33, 5/41, 6/55 of the realised sizes at `M_0 .. M_8`". Status: measured.
21. Non-monotone profile (L244-245): "not monotone at 7 of 9 machines"; m29 profile printed at L248-254.
22. Long and padded rows (L231-235): "`r(b_L) = 0, 0, 0, 5, 7, 13, 15, 27, 40` and `r(q') = -, -, -, -, -, 5, 8, 14, 30`"; "The long letter's row is below the short letter's at every rung, and the padded row below that".
23. Row occurrence counts (L215-226): "The top of the row is thin -- 6, 8 and 4 occurrences per period at the three rungs".
24. Per-letter counting statement (L519-523): "The number of admissible `x_0 (mod prod S)` is `prod_{p in S} (p - C_p(a, v))` ... This vanishes only if some `p in S` has `C_p = p`, which needs `p <= 6`, i.e. `p = 5`." Status: argued ("one line of counting", L517).
25. LP certificates (L539-548, L556-571, L754): "14 of 14 cells certified, 0 unsound" at m19 and m23 (14,134 and 79,483 exact operations); m29 "8 of 8 cells certified, 270,070 exact rational operations in total"; "22 of 22 cells + 3 tightness checks at m19, m23, m29 | exact rational certificates".
26. CERTIFIED SCAN-FREE (L577-580): "The row `v = 8` of `Dict_2({5..19})` is empty above `a = 20`; the row `v = 10` of `Dict_2({5..23})` is empty above `a = 25`; the row `v = 10` of `Dict_2({5..29})` is empty above `a = 35`."
27. `r(a_L) = 35` "certified scan-free by LP duality".
28. Residual band at rung 29->31 (L597-603): certified top 35, band `[15, 35]` with 21 realised sizes (`J_max = 5`, measured), `[13, 35]` with 23 (`J_max = 6`, universal); "The band's minimum slack equals the global budget slack, 16".
29. Implied constant (L469-470): "`c = 1 - (a_L - 3)/F(M) = 0.857, 0.727, 0.833, 0.800, 0.794, 0.837, 0.845`".
30. Ninth rung values (L651-653): "`r(12) = 46`, `mult(12) = 109,884,182`, `r(b_L = 25) = 40`, `r(37) = 30`".
31. Zeroth-order kill (L273-275): "at m19 the cell `(21, 8)` -- class `(1, 3)` -- is killed by that clause alone, with no LP run at all."

## Regularities whose mechanism is open

1. The pinned letter (L453-454, L473, L704-707): 8 of 8; "It is measured, open"; "Why the system may not be able to do that: not yet shown ... So the mechanism is NOT in hand".
2. The flat ratio (L209-210, L681-684): "`0.667, 0.800, 0.735, 0.814, 0.793` -- flat, at four fifths"; "no sign in the data of a `c` that improves as the machine grows".
3. The unexplained part of the deficit (L322-328): "**unexplained** | 0 | 3 | 3 | 3 | 3 | **4** | **8** | **9**"; "what is left is a covering-capacity fact with no closed form on file."
5. The extra holes (L431): `4` at rung 17, `17` at rung 23, `17, 19` at rung 29, `31` at rung 31, `45` at rung 37. "0 to 2 extras per rung"; mechanism: open.
6. The maximising `a` minimises `C_5` at 7 of 8 rungs; the exception is 31->37 (L332-333). reason: open for the exception.
7. `G(a_L) = F` exactly at rungs 13, 19 and 37 (L446); at 31->37 "`G = 58 = F` exactly" (L463).
8. Local contrast inverted at `{5..17}` only (L300). reason: open.
9. Held gears needed by the certificates at m29: 0, 3, 1, 2, 1, 0, 2, 0 for `a = 36..43` (L559-566); "Only `a = 37` needed a third held gear" (L570). mechanism: open.
10. "three different routes, all silent at the same rung" (L620-623).
11. m29 profile (L256-258): "every multiple of 5 (`20:35, 25:30, 30:25, 35:20`) stands above both its neighbours by 7 to 10, and the sizes `= +-1 (mod 5)` ... sit at the bottom." The filter gives the classes; the amount (7 to 10) has mechanism: open.
12. "`#v` with `G(v)` in `[F, F+3]`" = 28/33 at rung 29 against 14/23, 14/41, 18/55 at rungs 23, 31, 37 (L451). No comment in the document.

## Construction arguments

1. Endpoint cost (L52-59): "both ends are openings, so `x` must avoid `T_p` and `x + v` must avoid `T_p`". Complete as stated.
2. Free caps (L45): "`r(v) <= F(M)` trivially and `r(v) <= F_2(M) - v` by the definition of `F_2`".
3. Pre-registered mechanism (L76-83): "Gear 5 blocks two of every five columns and is the machine's dominant blocker; the three openings cost it `|T_5 union (T_5 - a) union (T_5 - a - v)|` classes out of five ... so the letter's gear-5 cost is a statement about `q' mod 5` and `q' mod 3` and nothing else."
4. The pair filter (L264-266): "`x_0` must avoid `T_p union (T_p - a) union (T_p - a - v)`, a set of at most 6 residues; so for every `p >= 7` some `x_0 (mod p)` survives for EVERY `(a, v)`, and only `p = 5` can exclude a class outright."
5. The closer law (L350-354): "Every prime factor of `q' -+ 2` other than `q' + 2` itself is smaller than `q'`, hence already a gear of `M`; and both ends of a gap of `M` are OPENINGS of `M`, which no gear of `M` strikes."
6. Gear 5 in a 10-gap (L387-390): "`10 = 0 (mod 5)` puts the two ends in one gear-5 class, and each of gear 5's two teeth then strikes the interior exactly twice." Complete.
7. Twin gear is big (L405-407): "the lower twin `q' - 2` enters `Leg(a_L)` as a BIG gear, and a big gear in `Leg` changes its endpoint cost from 4 to 3 out of `p >= 11` classes -- one part in eleven or more, against gear 5's one part in five."
8. Mirror (L178-179): "`D = D^T` at all nine machines (the mirror `k -> P - k`), so the row is side-blind and `r(v)` is one function, not two." Complete.
9. Mechanism assembled (L477-487): "Two independent things can stop it. 1. **The three openings themselves** ... 2. **The blocked columns.** `a + v - 2` columns must be covered by the gears of `M` avoiding three fixed positions. That is the same covering problem that defines `F` and `F_2`; it has no closed form on file".
10. Per-letter impossibility (L519-528): "for every `S` and every `(a, v)` not killed by gear 5 alone, admissible configurations exist mod `prod S`, for every `S`, however large."
11. Nothing above `F` to check (L573-575): "Since the same vehicle certifies `F(19) <= 25`, `F(23) <= 34` and `F(29) <= 43` outright at `k = 2` ..., there are no cells above `F(M)` left to check". Complete for three machines.
12. Gate ladder consequence (L589-593): "If `r(a_L) <= c F(M)` with `c < 1` were PROVED for all rungs ... above `c F` the largest piece of a fusion admits no `J >= 3` word, so the frontier there is `Rest_2` and the obligation is the PAIR statement".
13. The empty mechanism at the rung that matters (L617-620): "`a_L = 10 = 0 (mod 5)`, so `c_5(a_L) = 2` and the filter forbids NO neighbour class at all. The rung whose band matters most is exactly the rung where the residue mechanism is empty." Stopped there.
14. The candidate (L702-707): "What would have to break it: a machine `M` and an incoming gear `q'` with an adjacent pair `(a, a_L)` of span more than `F(M) + 3`. Why the system may not be able to do that: not yet shown. The pair filter forbids it only when `c_5(a_L) >= 3` and only for one or two residue classes; the `F_2` cap allows spans up to `F_2(M)`".

## The owner's words

none attributed to the human. References to "the brief":

## Open leads

1. "**It is measured, open, and proving it is the single thing this branch hands forward.**" (L689), the pinned letter.
2. Child 1 (L712-713; L707-709): "*The pinned letter on the counterfactual family* ... if the pinned letter survives 60 family members it is structural; if it breaks it is an accident of the real teeth." Not run in this document.
3. Child 2 (L714-718): "*The certificate as a family, not as instances* ... whether the dual weights at the cell `(a, a_L)` have a form in `a` and `a_L` that survives the machine, which would turn the per-machine certificates into a per-rung lemma."
4. "Why the system may not be able to do that: not yet shown." (L704).
5. "The capacity half is untouched and it is the larger half, growing 3, 3, 3, 3, 4, 8, 9 across the rungs." (L693-694).
7. "That is where the parent branch's TOP LAW lives." (L614-615).
8. "between `c F` and the deep-chain cap `(F + q')/J_max` the CHAIN statement remains." (L593).
9. No LP certificates at rung 31->37 (m31); the vehicle was run at m19, m23, m29 (L174).
10. The striker census runs to `{5..23}` only (L172, L382-385).
11. "the pattern of the LP lane's own ladder (more held gears, primorial cost) reappears inside one row" (L570-571).
13. "Outside the project: not checked (no web access)." (L673).
