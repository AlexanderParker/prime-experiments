# research/proof/valves_review.md

## Objects

1. Vocabulary: "ENGINE, MANIFOLD with its smooth zone `[1, Q]` and quiet zone `(Q, Q^2]`, VALVES, EXHAUST; charge `s x P`, air `s`, fuel `P`, the pure charge `(1, 1)`, back pressure = the manifold's strikes, valve timing = the placement residue law, knocking" (L9-12).
3. The split parameter Q: "the cut `Q` that separates manifold from exhaust", measured at three values: "`Q = q` (the manifold empty)", "`Q = Z = isqrt(6P + 1)`, the square root of the engine's period", "`Q = 10^5, 3 x 10^5` with `q = 5..13`" (L22-37).
4. The two coordinates and the fold: "The two coordinates are related by the fold `k = (n + 1)/6` on `n = 5 (mod 6)`, and the fold is not a definition of the valves but their first act" (L39-40).
5. I1, the conjugacy: "(a) The manifold's L19 ...: on residues modulo a wheel `W` whose gears leave 6 invertible ..., `n -> 6^{-1}(n + 1) (mod W)` carries the manifold's open-pair set exactly onto the same gears' opening set in the column coordinate ... (b) The literal fold `k = (n + 1)/6` on the integers `n = 5 (mod 6)`, which is the map the valves use" (L51-57).
6. The first valve: "The column coordinate is the manifold's open set after valves 2 and 3 have fired" (L91-92).
7. I2, the anchoring valves and the corridor: "The engine's four smallest gears 2, 3, 5, 7 acting on the manifold's open set. In columns this is the corridor `E_35 = {0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}`"; "On the raw line ... three classes mod 30 (`{11, 17, 29}`) and fifteen mod 210" (L113-118).
8. I3, the family decomposition and the pure charge: "In the quiet zone every open pair carries the label `(s, s')` of the smooth parts of its members, `gcd(s, s') | 2`; ... Each family is one valve; the engine strikes the air `s` or `s'` of every family but `(1, 1)`; the pure charge is the twin primes above `Q`" (L166-170).
9. The walk in the zone: "`nextadm(x) = min(least q-smooth >= x, min_s s x nextprime(max(Q, ceil(x/s))))`, the mex over residues replaced by a minimum over smooth scalings of the next-prime function" (L196-198).
10. I4, home strikes and echoes: "On `(C, C^2]` above a cut `C`, a strike by a gear `p > C` on `n` is a HOME STRIKE (`n = p`) or an ECHO of a gear at or below the cut (`n` has a prime factor `<= C`)" (L228-230).
11. Home column and doubly occupied placement: "a manifold gear is placed at its home column `h(g) = round(g/6)`" (L245); "at every tier a doubly occupied placement is a twin of that tier's own range" (L261-262).
12. I5, the twisted copies: "A manifold gear `g` strikes an engine-open column iff, writing the struck member as `g m`, the cofactor `m` is `q`-rough and the partner `g m -+ 2` is `q`-rough; in the `m` coordinate that is the opening set of a twisted engine with teeth `{0, -+2 g^{-1}}` at every engine gear" (L285-288). In charge words "back pressure: the manifold's strikes on the engine's open set" (L315-316).
13. I6, theorem (E) and its exception set: "For every column with `6k - 1 > q`, `k` is blocked under `{5..q}` iff it is blocked under `{5..floor(sqrt(6k + 1))}` ... The exception set is exactly the twin gear pairs striking their own home columns, all below `(q + 1)/6`" (L334-337).
14. d_0 and the initial run: "`d_0` is the column of the first twin above the top gear" (L347); "the initial run `[1, d_0 - 1]` is a chain of effective-machine bricks fused at junctions by the engine's twin gear pairs" (L349-350).
15. I7, the placement residue law (valve timing): "As `r` runs over the residues mod `6h` coprime to 6 and nonzero mod `h`, the home column `k = (r -+ 1)/6 mod h` takes each of the `h - 2` non-tooth classes of engine gear `h` exactly twice and each of its two tooth classes exactly once" (L382-384). In charge words "valve timing is the law of the engine striking the PARTNER of a placed prime" (L402-403).
16. I8, the island witness and K(d): "some island offset `i = 5, 10, 12, 17 (mod 35)` in `[1, d)`, `d = 2 u_q`, is an opening of `{5..q}` past the column of `q^2`"; "`K(d)` is the fewest gears above 7, each at one phase of its choosing with its two classes at the fixed separation `2 x 6^{-1}`, that strike every island of `[1, d)`" (L424-429).
17. I9, the four cells: "Every column classified by (engine state, manifold state)" (L465); translated into zones at L480-484.
18. I10, the zero-interaction region: "A proper strike of a manifold gear on an engine-open column has member `g m` with `m` `q`-rough and `m > 1`, hence the member is at least `q'^2 > q^2`" (L510-511); "a property of every split, not of the window" (L522).
19. The translation categories: "'Transfers' means the statement is about residues or counts and is the same on the raw line; 'scales' means it is metric on the valves' domain and carries over at scale 6;
20. The tooth-counterfactual family: "moving a tooth to `+-v` makes a machine that removes two arbitrary classes" (L617-618).
21. The knock (M74): "The real teeth glue at 2.4x the matched family" (L656).
22. The loaded regime and the free regime: "5h's growing order is a property of the LOADED regime (small gears present)" against "The manifold's own interaction order in the free regime is two" (L729-732); the core "`{g <= F_top + 1}`" (L734).

## Laws, each with its status

1. L19 conjugacy: "KERNEL `conjugacy`, `exists_column`, `conjugacy_census`"; "0 mismatches in 12 wheels, 2.2 million residues" (L52-56); "KERNEL for the map; PROOF for the transfer principle" (L62).
2. M3 / B.1: "`d_g = 3^{-1} (mod g)` ... is the manifold's separation 2 seen through the fold: `2 x 6^{-1} = 3^{-1}`. EXACT 1,200 of 1,200 cells ...; PROOF, one line" (L63-65).
3. d5 L59 anchoring dichotomy: "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` ... or `g = 2` ...; no other gear folds. PROOF + EXACT, 23 wheels" (L67-68).
4. d5 L56 rescaling law: "`F(G + {2, 3}) = 6 F_col(G) + 5`, `F(G + {2}) = 2 F_2(G) + 1`, `F(G + {3}) = 3 F_3(G) + 2`. PROOF (mechanism) + EXACT, 30 of 30 wheels" (L70-71).
5. d1 L20 / d2 L34: "no fold in the manifold: its open pairs are equidistributed mod 2, 3, 6 to within 2 in every class; ... no manifold anchor ... PROOF + EXACT" (L74-75).
6. Manifold metric laws: "run ceiling is `q' - 3` (d1 L10, KERNEL)" (L98); "dominoes ... d1 L15 `prod(g - 4)`", "step-2 chains ... ceiling `q' - 2`", "forbidden gap 4 (d1 L4)" (L105-106). I2:
7. `E_35` "is exactly the opening set of the sub-engine `{5, 7}` in columns", spot-checked (L115-116).
8. M24 corridor: "Partly KERNEL (`Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`, `TierA.*`)" (L121-124).
9. M41 gear-5 lock: "PROOF, five cases; exhaustive to `L = 2000`; 1.7 million window stretches"; M42 slot rule: "EXACT, eight full periods" (L125-127).
10. M49: "931 of 1,225 pair classes mod 35 admissible. EXACT, 8.8 million openings" (L128-129).
11. M66 corridor resonance: "MEASURED" (L130-131).
12. C21 reachability landscape: "`|Bar(g)| = (g + 1 - chi_g(2) - chi_g(-2))/4`; the doubling law. PROOF + EXACT" (L132-135).
13. C26 anchor rigidity: "miss fair share by fewer than 30 in every window to `Q = 5000` ... PROOF + EXACT, 400,000 gear-rows" (L136-138).
14. M14 alignment law: "openings are isolated points and dominoes, `prod(q - 4)` dominoes. PROOF" (L139-140).
15. Family classes of P mod 30: spot check at q = 5, Q = 1000 for six families, "exactly the predicted sets" (L144-147). I3:
16. d6 L60 family decomposition: "PROOF" (L166).
17. d6 L57 zone rule: "PROOF, 45 machines, 0 exceptions; KERNEL `quiet_zone`"; L58 two edges: "PROOF, 45 of 45"; L59 stratification: "PROOF, 0 violations in 5.4 million pairs" (L173-176).
18. d6 L61: "the exact count and the `q`-independence of every family: PROOF + EXACT, 13 machines, 0 mismatches" (L177-178); census "27,411,455 at `Q = 10^5` and 203,707,420 at `Q = 3 x 10^5` for every engine `q = 5, 7, 11, 13` ... EXACT" (L179-181).
19. W103: "the manifold's quiet-zone record at `Q` is the largest gap between consecutive twin primes in its low strata, shortened only where a `q`-smooth number with a prime neighbour lands inside the gap; identical across the four engines at 14 of 19 values of `Q`. MEASURED, mechanism stated.
20. The air pair splitting a record: "the twin gap 1,452 after 850,349 is split to `151 + 1,301` for `q = 7` by the pair `(850500, 850502)` ... EXACT" (L188-191).
21. d6 L63 prime-gap floor: "PROOF, 48 machines; truth 3.2 to 24 times the floor"; L64 U-profile: "MEASURED" ("the bottom wins 28 of 48");
22. d6 L62 the walk in the zone: "PROOF + EXACT, 11,489,920 positions and 600,000 pair walks, 0 mismatches" (L196-198).
23. The mirror, d1 L7: "KERNEL, no hypothesis" (L199); census near-equality "313,608 against 312,952 for `(3,1)/(1,3)` at `Q = 10^4`" (L200-202).
24. C27 structured-families identity: "PROOF + EXACT" (L219-220). I4:
25. X5 exhaust cap: "KERNEL (`exhaust_home_or_echo`, `open_iff_twin`, `wheels_open_iff_twin`, unconditional for `2 <= q` ...)"; X15: "PROOF, 7,357,725 strikes, 0 exceptions"; X17: "exactly two home strikes (57,344 incidences, 2.000 per open pair): MEASURED"; X18: "MEASURED ... and PROOF by L58"; X19: "MEASURED" (L234-241).
26. C1 the route "KERNEL"; C16 the layer law "KERNEL" (L242-243).
27. W9: "EXACT, 2,338 placements"; W10: "doubly occupied placements number the twin pairs in `(q, Z]`, and 'for every `q` there is one' is equivalent to the conjecture. PROOF"; C10: "EXACT, 15,549 checks"; C3: "twins = both-open + home-only, exact over 38,889,216 columns" (L245-250). I5:
28. C6: "EXACT, 4,676 copies, 17,035,903 cofactors, 0 mismatches" (L292-293).
29. EXACT, 0 exceptions" (L294-295).
30. C14 switching identity "`E = 2D + Q` ...: EXACT, five machines; an identity, not an inequality"; C15: "EXACT"; EXACT" (L297-301).
31. C25: "one curve in `t = ln g / ln Q'` (fair share below `t = 0.55`, 1.87 as `t -> 1`), white residual over 105,919 gear-rows ... EXACT" (L302-304).
32. C19: "at most three per rung ... MEASURED, 666 rungs" (L305-306). I6:
33. Theorem (E): "PROOF, one line"; exception set "7 of 7 count matches at `q = 23..997`" (L335-337); M7: "KERNEL (`Gear.R_eq_zero_of_below_sq`, `Layer.slot_cap`)" (L340-341).
34. M53 position-length frontier: "`R_min(L) = 1` for `L < d_0`, `R_min(L) >= 3.25 L` for `L >= d_0`, 0 exceptions in 113 period cells and 8,375 window cells; `c = 1.25` unconditional from the ladder. PROOF + EXACT" (L342-344).
35. C28: "from `q = 1427` the longest blocked run of `[1, W]` is the initial run from column 1 (2,038 of 2,038 rungs), so the window statement is exactly `d_0 <= W` ... PROOF + EXACT"; C30: "`(d_0 - 1)/(q/6)` in `[0.97, 1.35]`, median 1.005, over 2,254 rungs. EXACT" (L345-348).
36. Position_frontier 3(c): "28 pieces at `q = 997`. EXACT" (L349-351); C29: "EXACT, 152 rungs"; C33: "`F_W` is the largest twin gap in `(q, q'^2)`. EXACT"; C32: "EXACT" (L353-355). I7:
37. C9 placement residue law: "PROOF (one line) + EXACT, 25 (machine, gear) pairs, all residues; real top primes at `q = 23` give per-class ratios 1.93-2.05 against 2.000" (L385-386).
38. C11 origin law: "from `q = 19` the longest both-open stretch of the period starts at column 0 and ends at the first twin both of whose members exceed `Z`" (L390-391); C4's home-only sub-cell "3, 9, 26, 78, 268 = the twin pairs in `(q, Z]`" (L392).
40. Raw-line timing, spot check h = 5, 7: "exactly one forbidden class of `g` per gear per sign" (L398-401). I8:
41. C20/C22 island witness: "EXACT, 0 exceptions in 17,748 primes and 52,574 integers to 200,000"; K(d) "exact at 23 arcs to `d = 1330` (3 .. 22), ILP-certified, growth `d/(ln d)^3`" (L427-430).
42. C23, C24, N-C6 ("PROOF, 324 million residues"), N-C7 ("`P > q^2` at every `d >= 70`"), C34 ("the first moment with the `s = 2` correction predicts 16.51 failures against 17; the second moment dead by proof") (L433-440). I9:
43. C4 the four cells at q = 23 with coupling "1.0197, 0.9455, 0.8659, 0.8451, 0.8300 at `q = 11..23`, the other three cells within 5% of independence. EXACT" (L465-469).
44. C5 ("longest run exactly 2 - gear 5 alone"), C12 ("24, 82, 153, 254, 501 columns, 1.85-3.66 times the sum of the two machines' own closed records, with the engine closed at 1.005 of its average rate inside it"), C13 ("twin-free stretches of 502 columns against a window of 83"), W4-W8 (L471-478). I10:
45. C2: "PROOF + EXACT: first proper kill at columns 28, 60, 60, 140, 140 against window tops 20, 28, 48, 60, 88 (`q = 11..23`)" (L512-513); C17 square gate "153 open, 514 shut"; C18 "`L < d` at every `q` above 53" (L516-519). Section 4:
47. "The mex closed form (L30/L32/L50, and L62 in the zone)" (L681); "The record rule (L69, KERNEL) and the parity law (L17)" (L687); "The partner law (d1 L3, KERNEL, no hypothesis)" (L698).
48. Face O (5h): order "grows like `K - 3` (1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`); pairwise laws prove the adversarial lemma at `K = 4`" (L720-722).
49. "The collision law (d2 L29, PROOF): in a window with every gear `> L + 1` no three distinct traces pairwise intersect"; record "L17 `2m - (m mod 2)`; increments `+3, +1`" (L727-730); "L49 (no bound linear in `m` on a range: `F_range >= (m log m)/2 - s(q)`) and L55 (no saturation ...)" (L737-738); "the core/tail rule (d4 L53)" (L733).
50. M71, M72: "against gear sets the real machine is on the good side (M71: twin gears help; M72: an optimal 10-gear blocker)" (L704-705).

## Regularities whose mechanism is open

1. M66 corridor resonance: "big gaps recur at slot separations 35, 70, 105 with left endpoints in `{10, 12, 18} mod 35`. MEASURED" (L130-131). mechanism: open.
2. The knock (M74): "The real teeth glue at 2.4x the matched family.
3. The island witness: "0 exceptions in 17,748 primes and 52,574 integers to 200,000"; "one class `i = 12 (mod 35)` suffices from `q = 5477`, the free island sits in `[1, 0.152 d)` and its absolute offset never exceeds 2,392" (L425-427). Read here as "face E4, twin-Bertrand at scale `q/3`" (L446); mechanism: open.
4. C30: "`(d_0 - 1)/(q/6)` in `[0.97, 1.35]`, median 1.005, over 2,254 rungs" (L348); "the first pure charge sits essentially at the smooth zone's edge" (L365-366).
5. C28: "from `q = 1427` the longest blocked run of `[1, W]` is the initial run from column 1 (2,038 of 2,038 rungs)" (L345-346).
6. C18: "`L < d` at every `q` above 53" (L518-519); read as face E4 (L531-532).
7. M53: "`R_min(L) >= 3.25 L` for `L >= d_0`, 0 exceptions in 113 period cells and 8,375 window cells" (L342-343); only "`c = 1.25` unconditional from the ladder" (L343-344).
8. C12: inside the twin-free record "the engine closed at 1.005 of its average rate" (L474-475, L628-629).
9. C4: the both-open coupling "1.0197, 0.9455, 0.8659, 0.8451, 0.8300" with "the other three cells within 5% of independence" (L468-469). Named "the `s = 2` handicap on the twin count (R4.a)" (L486); "the deficit grows" (L804-805).
10. C5: "the both-closed cell reaches the engine's record to `q = 19` and falls short at 23" (L472).
11. Face O: least order "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`" (L721); "a new gear's net contribution to coverage turns negative once the small gears' strike sum passes one half" (L722-723).
13. C34: "the first moment with the `s = 2` correction predicts 16.51 failures against 17" (L439).
14. C19: "the new gear `q'` bites at most three isolated spots of its section, spaced `>= (q' - 1)/3`. MEASURED, 666 rungs" (L305-306). The translation gives "the twisted copy of `g = q'` cut to `m < q'`" (L322); the bound three is not derived here.
15. C31: carried gears "`{7, 17, 31}` at `j = +-1`" and "the chain of landings, which has no rule" (L643-645).
16. X19: "the exhaust's share of the open pairs is 0.000% on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6% by decade. MEASURED" (L240-241).
17. W103 "identical across the four engines at 14 of 19 values of `Q`" (L186); L64 "the bottom wins 28 of 48" (L194).
18. Family rates from the spot check: "`(3, 1)` at 0.734 of `(1, 1)`, `(1, 5)` at 0.30, at `Q = 1000`" (L222-223).

## Construction arguments

1. The fold as the first valve: "valve 2 strikes every even `n` (one tooth, `n` and `n + 2` both even), valve 3 strikes `n = 0, 1 (mod 3)` (its two teeth adjacent, L59), and what survives both is exactly `n = 5 (mod 6)`, on which `k = (n + 1)/6` is a bijection onto the columns and an isometry up to the factor 6. So on the valves' own domain the metric DOES transfer, at scale 6" (L81-85). Ends at L86.
2. Why L19 cannot be the valves' map: "L19 is a residue statement and needs 6 invertible, so it excludes exactly the two gears that fold, 2 and 3" (L80-81); "metric laws ... are not [common property], because the residue map is not an isometry" (L60-62).
3. Which gears fold: "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` (its two teeth `0, -2 = 1` adjacent) or `g = 2` (one tooth); no other gear folds" (L67-68).
4. The manifold's short-range structure cannot reach the valves: "`n` and `n + 1` differ in parity, and among `n, n + 2, n + 4` one is a multiple of 3. Valves 2 and 3 burn every one of them" (L107-108). Ends at L108-109.
5. Nothing to cohere: "on the raw line there is nothing to cohere: every gear's teeth are `{0, -2}` by the definition of a strike" (L103-104).
6. The smallest-distance law of the pure charge: "twins at raw distance 6 occur (prime quadruplets) and never three in a row (one of `P, P + 6, P + 12` is a multiple of 5 or has a partner that is)" (L152-153). Ends at L153-154: "the smallest-distance metric of the valves' open set belongs to the engine's 5, not to the manifold's `q'`."
8. One family no valve touches: "the engine strikes the air `s` or `s'` of every family but `(1, 1)`" (L169); "the valves' open set in the quiet zone is one family, `(1, 1)`, whose count is a property of the integers and not of the engine" (L209-211).
9. The exhaust is home-or-echo: "The exhaust's whole action on the manifold's quiet zone is home strikes and echoes; its first strike that is neither is `p_1^2`" (L230-231); "for `g^2 > N` every multiple of `g` in `[1, N]` is `g` or has a factor below `g`" (L236).
10. Home strikes at every tier: "Home strikes exist at every tier, and at every tier a doubly occupied placement is a twin of that tier's own range" (L261-262).
11. No smooth-zone twin in the valves' open set: "the manifold strikes its own twins in `(q, Q]` (both members are its gears) ... Consequence for the valves: the valves' open set never contains a smooth-zone twin" (L268-270).
12. The twist is a coordinate artefact: "Dividing by `g` sends `{0, -2}` to `{0, -2 g^{-1}}`. So the twist is an artefact of the column coordinate" (L312-313). Ends at L328-330 (switching gives an identity; no asymmetry at q <= 23).
13. The engine is its own exhaust: "above its own placement prefix `[1, (q + 1)/6]`, every strike of the engine is an echo of a gear below the column's square root" (L357-358). The run argument
14. A lower bound on d_0: "since no fuel exists below `p_1 = q'` (L58), `d_0 >= q'/6` trivially" (L364-365). Followed by the measured median 1.005 (L365-366); no upper bound.
15. Valve timing: "the engine burns the air `s'` in one class of `g` per gear; the density of placed primes with an engine-open partner is `prod(1 - 1/(h - 1))`, dimension 1, provable ... The pure charge needs the partner's fuel `P'` to be a single prime as well, i.e. the partner free of every manifold gear too; that is the dimension-2 step" (L404-408).
16. The manifold cannot kill in the window: "A proper strike of a manifold gear on an engine-open column has member `g m` with `m` `q`-rough and `m > 1`, hence the member is at least `q'^2 > q^2`; the manifold cannot kill anything in the window" (L510-512); "the multiples `q' m` with `m` `q`-rough and `m < q'` do not exist because `q'` is the next prime" (L527-528). Carried to PROOF (C2).
17. The square gate: "`q^2` is `q`'s first strike that is not an echo, and the walk from `q^2` needs gear `q` iff no smaller gear strikes that column, i.e. iff `q^2 - 2` is prime" (L528-530). The walk
18. The manifold has no phase: "the manifold has no phase (its gears' positions at `n = 0` are fixed by the definition of a strike)" (L452-453). Used to stop K(d) at L453-454.
19. The islands: "offsets that valves 5 and 7 can never burn at any `q`" (L447). Ends at "twin-Bertrand at scale `q/3`" (L446).
20. Interaction order: "in a window with every gear `> L + 1` no three distinct traces pairwise intersect, so the record cover is a perfect tiling for even `m` and wastes one unit for odd `m`" (L727-729); "5h's growing order is a property of the LOADED regime (small gears present), which the engine is always in (its smallest gear is 5, never large ...)" (L730-732).
21. The engine as a manifold-type machine: "`F_engine = (F_raw({2, 3} + {5..q}) - 5)/6`. The manifold's record laws apply to that gear set in principle and reduce, in the loaded regime, to L69's scan" (L742-743). Stops there.
22. Engine size and the count: "raising `q` adds valves and changes no family's count. So no engine size helps the pure charge's count" (L674-675).
23. The bottom stratum: "in the bottom stratum `(Q, 2Q]` every open pair is a twin or has a smooth member (L59), so the count in the bottom stratum is the twin count plus a Stormer-type count. Locates face A; does not move it." (L685-686).
24. The walk from q^2: "the walk from `q^2` in the zone is decided by the next primes above `q^2/s` for the smooth `s`" (L710-711).
25. The tooth-counterfactual family has no raw-line existence: "On the raw line a gear's teeth are `{0, -2}` by definition ...; moving a tooth to `+-v` makes a machine that removes two arbitrary classes ... with no partner law" (L616-619).
26. The smooth zone holds no pure charge: "the smooth zone has none: every Stormer pair is all air, burnt by the engine" (L480-481).
27. No saturation: "`F_range` linear in the largest gear because the smooth zone is `[1, Q]` whatever `N`" (L738).
---

## The owner's words

1. "Vocabulary is the owner's (`agents-shared.md`)" (L9).
2. R4's REFINEMENT "(theory_tree.md, owner 2026-09-06) defined the top machine as 'the primes above `q` up to the range's edge, teeth `+-6^{-1}`, every gear starting at column 0'" (L93-94).
5. "R4's ZONES (repeating / non-repeating / silent gears on a range of `K` columns; the effective top machine on the range is `{q'..sqrt(6K)}`)" (L251-252). The document attributes this to node R4 without naming the owner.
6. The lane's mandate (L3-6) comes from the hybrid step that valves_reconcile.md L3 calls "The owner's hybrid first step"; carried out as this document.

## Open leads

1. The knock against an admissible family: "The knock is measured against the inadmissible family; whether it survives against an admissible one is not on the record" (L705-706); "Kept as the standing knock, with that flag" (L658).
2. What each PARTIAL interface "leaves" (L627-658): C12/W103 "the length"; C5 "gaps"; C25 "the maximum (face A4)"; C26 "everything after the first gear above the anchor"; C27 "the `(s, s')` families"; C19 "the twins between the bites"; C17/C18/C29 "the walk length between them (E4)"; C31 "the chain of landings"; C11 "the quiet-zone record"; L63 "a factor 3.2 to 24 to the truth"; L64 "how long"; C34 "the transfer"; the placement residue law "the manifold's action on the same partner, dimension 2". None is given a next step in this document.
3. The (s, s') families "carry their own rates" and C27 "does not cover them" (L221-224, L592-593). Whether a valuation-defined family bears on existence is not taken further here.
4. "the back pressure has no asymmetry to exploit, at `q <= 23`" (L330): the answer to the owner's Type II question is stated for q <= 23 only.
5. L19 "the record states it for gears `>= 7`; any gear `>= 5` will do" (L53): an extension asserted in passing.
6. "The families the raw line does admit are gear SETS (`A(K)`, the arc multiset) and the split `Q`" (L703-704): named as the admissible reference classes; no test against them beyond M71, M72 is cited.
7. M66 corridor resonance (L130-131): MEASURED, nothing further.
8. C5: "falls short at 23" (L472): no continuation.
9. Predictions P1-P5 "for the reconcile step" (L759-805). Picked up: valves_reconcile.md (document 2) L14-17 scores predictions 1, 2, 3, 4 and the red flag.
10. The review-lane objects left in columns: K(d) "stays in columns" (L454), C31, C32, the gear-5 lock and slot rule "PARTIAL" (L151, L607-608). valves_reconcile.md L49-57 keeps them "PARTIAL with the review's translation attached"; nothing further in this lane.
