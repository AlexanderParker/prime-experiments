# research/proof/ladder_proof_map.md

## Objects

1. **Twin centre** `s`: "`6 | s`, `s - 1` and `s + 1` both prime (the twin `(P, P+2)`, `s = P + 1 = 6c`)." (L106)
2. **Stretch of a twin**: "the columns strictly between `P^2` and `(P+2)^2` are exactly `6c^2 + j`, `|j| <= 2c - 1`, with members `s^2 + 6j - 1` and `s^2 + 6j + 1`; the centre member is `P(P+2) = s^2 - 1`" (L107-109).
3. **Rung** `s -> s'`: "a twin centre `s' = s^2 + 6j` inside the stretch" (L111).
4. **Base-open offset at depth x**: "neither member has a prime factor `<= x`; canonical depth `x = floor(sqrt s)`." (L112)
5. **LadderHyp**: "every twin centre has a rung." **NearTwinHyp B**: "a rung among the first `B(s)` base-open offsets ordered by `|j|`." (L113-114)
6. **RegionHyp**: "a twin centre between every pair of consecutive prime squares, p >= 5" (L22; L383-384). **WindowHyp**: "twin centre in [q,(q+1)^2), all q >= 6" (L25); "for every `q >= 6` a twin centre `u` with `q <= u - 1` and `u + 1 < (q+1)^2`" (L386).
7. **DepthHyp**: "the (5,7) tree has a node at every depth" (L28); "`Depth n s`: the nodes of the rung tree from 6 by depth." (L254); `treeNodes` (L365).
8. **ChainHyp**: "chains of every finite length, any root" (L31); "for every n there are twin prime pairs P_0, ..., P_n, each strictly between the squares of the previous" (L317-318).
9. **AlmostAll c delta eta**: "eventually in X, the twin centres up to X number at least X^(1-eta) and the twin centres up to X with fewer than c s/(log s)^2 rungs number at most X^(1-delta)." (L344-345)
10. **NoConsecutiveLeaves / NoSingleRung**: "of two consecutive twin centres one has a rung"; "a twin centre with a rung has a second." (L393-394)
11. **ProductRung, ProductHyp, SixHyp**: "`ProductRung s t u`: a twin centre `u` strictly inside `((s-1)(t-1), (s+1)(t+1))`. `ProductHyp`: every twin centre `t` has a product-rung with some twin centre `s <= t`." (L372-373); SixHyp "a twin centre in `(5(t-1), 7(t+1))` for every twin centre `t`" (L375).
12. **ShortInterval theta**: "eventually in x, a twin pair with both members in (x, x + x^theta]." (L355)
13. **CoveringHyp**: "two free classes per gear 5..q never cover the q^2/6 columns of the window of q" (L42); `Gear`, `Struck`, `FreeCovers`, `FreeUncoverable` (L416).
14. **MaxGapHyp / MaxGapBelow**: "`MaxGapBelow q L`: every run of `L` columns holds a column no gear `5..q` strikes. `MaxGapHyp`: for every prime machine `q` this holds with `L` the window's column count." (L429-430)
15. **`F(x)`**: "the longest run of consecutive columns struck by the primes `<= x`" (L155-156); "the rigid covering record F(q)" (L67-68).
16. **Record pigeonhole (L3)**: "L columns -> >= L/(F+1) open" (L129).
17. **Index and the cube bound**: first-twin index among base-open offsets (L159-160, L226); "B(s) = ceil(0.0695 (ln s)^3)" (L229); "NTH_61" (L234); "W(61) = prod_{5<=g<=61}(g-2)/g = 0.137565" (L225).
18. **Path**: "a sequence of twin centres each a rung of the previous" (L240-241).
19. **Universal clearance classes `U_g`** (L262-263); the class "`j ≡ 0` of the lower member" (L408).
20. **Leaf**: "a twin centre s whose stretch holds no twin" (L290).
21. **Offset families**: "f(c) = kc + r, k in {0, +-1, +-2}; members s^2 + ks + 6r -+ 1." (L271)
22. **The certificate**: "Per rung: `j_k`, `s_{k+1} = s_k^2 + 6 j_k`, the bound `|j_k| <= s_k/3 - 1` ..., and Lucas/Pratt certificates for both members." (L210-211)
23. **Product forest** (L66, L378); **rung forest** "with unique parents" (L264-265).
24. **`G_1(q)`**: a run of machine q with a single hole (L451-453).

## Laws, each with its status

Kernel ("in the Lean kernel with no sorries and only the standard axioms", L9-11):
1. **The lattice** (L21-47): `ladderHyp_of_regionHyp` (LadderRegion.lean); `depthHyp_of_ladderHyp` (LadderDepth.lean / LadderRegion.lean); DepthHyp `<==>` `treeNodes.Infinite` (LadderInfinite.lean); `chainHyp_of_depthHyp`; `twins_unbounded_of_chains`; AlmostAll -> ChainHyp (LadderAlmostAll.lean); NoConsecutiveLeaves + NoSingleRung (+ 6 -> 30) -> ChainHyp (LadderDichotomy.lean); LadderHyp -> ProductHyp -> twins unbounded and SixHyp -> ProductHyp (LadderProduct.lean); ShortInterval theta -> exponent-e chains -> twins unbounded (LadderShortInterval.lean); CoveringHyp -> window twin -> twins unbounded (LadderCovering.lean); MaxGapHyp -> window statement -> twins unbounded (LadderMaxGap.lean).
2. **Map lemmas** (L127-138): "[L1] normal form KERNEL, PROVED"; "[L2] twin gears strike only the centre KERNEL, PROVED" (`twin_gear_strikes_centre_only`, L110); "[L3] record pigeonhole ... KERNEL, PROVED (LadderBase.lean), conditional on a run bound F"; "[L4] min-gap: strikes of one gear >= (g-1)/3 apart PROVED (kernel: ManyBody.teeth_separation)"; "[L5] square-phase eligibility (g | s^2 - A => A square mod g) PROVED (KillPositions.lean form)"; "[L6] rung_gt"; "[L7] twinCentre_unbounded"; "[L8] twins_unbounded_of_ladder"; "[L9] NearTwinHyp -> LadderHyp"; "[C] canonical ladder certified, six rungs to 48 digits KERNEL (LadderCertificate.lean, LadderPratt.lean)".
3. **The certificate** (L210-219): chain "`6 -> 30 -> 882 -> 777978 -> 605249768610 -> 366327282402458541331692 -> 134195677832370611289419659133121237872763586710`"; `twins_unbounded_of_ladder_above` ("the hypothesis is assumed only above `10^47`").
4. **Path and depth forms**: `twins_unbounded_of_path`, `path_of_ladderHyp_above` (L240-242); `twins_unbounded_of_depth`, `Depth.ge`, `depthHyp_of_path`, `depthHyp_of_ladderHyp` (L255-257); `Chain.ge`, `twins_unbounded_of_chains`, `chainHyp_of_depthHyp` (L315-316).
5. **`chainHyp_of_almostAll`** "(0 < c, 0 < eta, 2 eta < delta < 1)", `twins_unbounded_of_almostAll`, "Standard axioms only; 0 sorries." (L345-348)
6. **`rungPow_of_shortInterval`** "(e >= 3, theta <= 1 - 1/e)", `chainsPow_of_shortInterval`, `twins_unbounded_of_shortInterval` (L356-359).
7. **`infinite_iff_depthHyp`**, `twins_unbounded_of_infinite` (L365-368).
8. **`productRung_gt`**, `productHyp_of_ladderHyp`, `twins_unbounded_of_product`, SixHyp implies ProductHyp (L373-375).
9. **`consecutive_of_twinCentre`**, `ladderHyp_of_regionHyp`, `twins_unbounded_of_region`, `windowHyp_of_ladderHyp`, `windowHyp_of_regionHyp` (L384-388).
10. **`good_step`**, `chainHyp_of_dichotomy`, `depthHyp_of_dichotomy`, `twins_unbounded_of_dichotomy` (L394-396).
11. **`lower_member_rough`**, `upper_member_iff` (L406-408); `UniversalClearance.lean` (L263).
12. **`struck_classes`**, `exists_unstruck`, `prime_of_unstruck_member`, `window_twin_of_free_uncoverable`, `windowStatement_of_coveringHyp`, `twins_unbounded_of_coveringHyp` (L417-421).
13. **`window_twin_of_maxGap`**, `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp`, `maxGapBelow_of_freeUncoverable` (L430-432).
14. **Field lemmas** (LadderFields.lean): `no_adjacent`, `strike_distance` / `strike_distance_ge`, `gear_count`, `holes_in_covered_run`, `thin_band`, `five_consecutive`, `four_consecutive` (L439-445).
15. **Widening** (LadderWidening.lean): `widening`, `twin_slot_persists`, `struck_periodic`, `tooth_of_class`, `align_single_hole` ("so G_1(q) <= F(q')"), `not_maxGapBelow_of_single_hole` (L449-454).
18. "Every twin centre to 10^6 has a rung, at least 3 from s = 42" (L57-58); "no leaf to 10^7, minimum positive rung count 2 (s <= 30), at least 21 on [1000, 8000]" (L398).
19. "the rung count is 1.3203 s / ln^2 s on the mean with a sub-Poisson spread (0.82) that belongs to any window of that length, not to the ladder" (L58-59).
20. "the rung-poor set at c = 1.0 is empty above s = 3,540 (to 10^5)" (L59-60).
21. "the first rung sits within 0.69 (ln s)^2 of the centre among the 61-rough offsets to 10^7 with a geometric tail, and within the cube envelope 0.07 (ln s)^3 to s ~ 10^200" (L60-62).
22. "the forest carries no structure beyond residues (inherited local factor identically 1; every absent residue pair forced)" (L62-63).
23. "every exact law on the record holds equally for the parity-twisted companion sets - only 'the members are prime' separates the twins" (L63-64).
24. "the 3,398 regions between consecutive prime squares to 10^9 are never empty and the twin stretches are the binding case" (L64-66; L389).
25. "the product forest has three roots to 10^6" (L66); "exactly three roots (6, 12, 18) to 10^6 and no empty window over 20,100 pairs" (L378-379).
26. "at level s/3 the rough columns of a stretch are about 60% rungs and 40% large-semiprime columns, share falling as 8.8/ln N" (L66-67).
27. "the rigid covering record F(q) = 34, 88, 91, 103, 118, 145, 160, 179, 213 at q = 23..67 (F(71) in [222, 259]) fits 0.17 q ln^2 q and beats the window q^2/6 by 2.5x or more at every computed q." (L67-69); "[L3a] ... exact to x = 61 (F = 179); measured 0.7 x ln x" (L130).
28. Covering form: "OEIS A072753 is below the window at every known `q <= 73` (tightest 24 against 26 at `q = 13`), ratio about `8.4 ln q / q`." (L423-424)
29. "index <= ceil(4 ln P) | MEASURED-HELD to 10^6 (max ratio 3.29)" (L189); "6|j| < 20 (ln P)^2 | MEASURED-HELD (worst 10.3)" (L176).
30. **Round 10** (L223-236): "L3@61 ... every twin's stretch holds >= (4c - 1)/180 61-rough offsets, no open input"; "mean first-twin index 0.0695 (ln s)^2 (measured 0.85-0.94 of it from ln s >= 7)"; "Predicted maximum to 10^6: 85-120 and i/(ln s)^2 in [0.45, 0.63]; observed 107 and 0.598."; "The mean tier 0.76 (log N)^2 equals the average twin gap (log N)^2/(2 C_2) = 0.757 (log N)^2 to three digits."
31. **The (5, 7) tree**: "depths 0-3 hold 1, 2, 5, 182 nodes" (L281); "all 2,619,059 depth-4 nodes" (L298); sampled depth 4 and 5 nodes "every node has a rung" (L306-309); "chains of length 8 by search (400-digit members) and 6 by certificate" (L319-320); "ten rungs to a 756-digit twin lower (BPSW), six Pratt-certified" (L309-310).
32. **Universal clearance**: "4 x 10^30 guaranteed 109-rough candidates against 8.9 x 10^4" (L264); cyclotomic offsets "(0.89 measured, 0.878 predicted)" (L267).
33. **Pricing theorem** and **conservation law**, stated as theorems of the random lane (L274-280): "for irreducible pairs the rung density at the family is K_f x 1.98/(ln X)^2 with K_f a finite Chebotarev constant";
34. ChainHyp from "a power-saving almost-all hypothesis".
35. "The largest known maximal twin gap is 35,640 near 7 x 10^16, so SixHyp and LadderHyp hold to 10^16 by computation."

## Regularities whose mechanism is open

1. **Every twin centre has a rung**, to 10^6 ("at least 3 from s = 42", L57-58), no leaf to 10^7 (L398). This is the open node H.
2. **Rung count law**: mean "1.3203 s / ln^2 s" with "sub-Poisson spread (0.82)" (L58-59).
3. **Rung-poor set empty above s = 3,540** (to 10^5) (L59-60).
4. **First-rung index**: within "0.69 (ln s)^2" to 10^7 and "the cube envelope 0.07 (ln s)^3 to s ~ 10^200" (L60-62); "index <= ceil(4 ln P)" held to 10^6, max ratio 3.29 (L189).
5. **Regions never empty**: 3,398 regions to 10^9 (L64-66).
6. **Product forest**: "exactly three roots (6, 12, 18) to 10^6 and no empty window over 20,100 pairs" (L378-379).
7. **The 60% / 40% split** at level s/3, "share falling as 8.8/ln N" (L66-67).
8. **The rigid record under the window**: `F(q)` "fits 0.17 q ln^2 q and beats the window q^2/6 by 2.5x or more at every computed q" (L68-69; L434-435).
9. **`A072753` under the window** at every known `q <= 73`, "ratio about `8.4 ln q / q`" (L423-424).
10. **"0.97/0.82 asymmetry unexplained"** (L185) - the document's own word.
11. **Reuse residual**: "residual +5 to +7% (two to three sigma) OPEN" (L192).
12. **Steered index** "4.53 +- 0.21 against a stated band 3.6-4.4: marginally above" (L193).
13. **Bound tiers**: "MEASURED-HELD (8 exceptions, last s = 12,162)" (L196).
14. **Mean tier equals the average twin gap "to three digits"** (L235-236).
15. **Far-out samples**: at depth 4 and 5 "every node has a rung; the 61-rough index mean 80 and 205 against the mean law 51-62 and 203-247" (L306-308).
16. **"6|j| < 20 (ln P)^2"**: "MEASURED-HELD (worst 10.3); fitted constant, factor-2 margin" (L176).
18. **Parity-twisted companions**: "every exact law on the record holds equally for the parity-twisted companion sets" (L63-64).
19. **"single-plug column | MEASURED-HELD; gate open"** (L172); **"steering s' = 0 mod Q | MEASURED-HELD above thresholds"** (L184);

## Construction arguments

1. **The twin gears strike the stretch only at the centre.** "the only member of that range divisible by `P` or `P + 2` is `P(P+2) = s^2 - 1` (proved, formalised)" (L150-151; L109-110). Complete.
2. **A rung climbs, so the ladder gives infinitely many twins.** "the ladder hypothesis implies twin primes above every bound, by induction from `(5, 7)`, since a rung strictly increases the centre." (L153-154).
3. **Record pigeonhole.** "a window of `L` columns contains at least `L/(F(x)+1)` base-open offsets ... so each rung's search is a bounded explicit list PROVIDED `F(x) = O(x^(2-e))`, a two-class Jacobsthal bound stronger than any proved." (L154-157).
5. **A leaf is sieve data.** "every composite member has a prime factor <= s - 1 (kernel `leaf_is_sieve_data`), so the leaf is a two-class covering of the window by the gears 5..s-1 with no analytic remainder." (L290-292).
6. **Depth needs no Konig.** "a node at depth n is a twin centre >= 6 + 2n (`Depth.ge`), so no Konig argument is needed" (L255-256); "The tree is finitely branching (the window is finite), so by Konig the depth form is equivalent to the existence of an infinite path and strictly weaker than the ladder hypothesis above any bound: a childless node does not kill it." (L257-260). Complete as a reduction.
7. **A finite tree has an empty level.** "a node at depth k is below 8^(2^k) and a missing level empties all levels above it, so a finite tree is exactly one with an empty level" (L366-367). Complete.
8. **The Euclid device.** "a gear `p` dividing the offset `j`, other than the twin gears, never strikes the lower member `s^2 + 6j - 1 = (s-1)(s+1) + 6j`" (L406-407).
9. **Almost-prime rungs do not iterate.** "(an almost-prime centre has no stretch)" (L338). Stops there.
10. **Almost-all gives chains.** "Proof by the disjointness of rung sets (parent_unique) and an induction on chain depth whose saving does not erode with depth." (L347-348). Complete as a conditional theorem; "LadderHyp and DepthHyp cannot follow from any almost-all statement; root-freeness is the whole difference." (L335-336)
11. **Short intervals land inside the exponent-e window.** "At x = (s-1)^e the hypothesis lands a twin pair within (s-1)^(e-1) of (s-1)^e, inside the window of width at least 2e (s-1)^(e-1)." (L357-359).
12. **Good step under the dichotomy.** "under both, a twin centre with a rung has a rung that has a rung (two distinct rungs a < b; the first twin centre after a is a rung and consecutive with a)." (L394-395). Complete conditional on the two hypotheses.
13. **The window statement from the ladder.** "the largest twin centre `<= q` has a rung past `q` below `(q+1)^2`" (L387-388). Complete conditional on LadderHyp.
14. **An unstruck member in the window is prime.** "a member coprime to 6, above `q`, at most `q^2`, with no gear factor is prime." (L418-419). Complete; the covering hypothesis it feeds is open (L422-425).
15. **Widening.** "below its own square a gear strikes only its home column or a column a smaller gear already strikes"; "a twin slot is unstruck in every machine whose gears stay below its members" (L449-451). Complete (kernel).
16. **A single-hole run aligns into a full run.** "a run of machine q with a single hole becomes a fully struck run of the next machine q' at a translate (periodicity and the Chinese remainder theorem), so G_1(q) <= F(q')" (L451-453).
17. **Field lemmas.** "a gear never strikes adjacent columns"; "two columns struck by the same gear are congruent mod p or at least (p-1)/3 apart"; "at most 2 ceil(L/p) strikes in a run of L"; "a run covered by the next machine holds at most 2 ceil(L/q') holes of the old one - the record sandwich's upper half"; "two gears never paint five consecutive columns, nor four unless they are 5 and 7" (L439-445). Complete (kernel); they lead to the same open lemma E4 (L454-455).
18. **Depth cancels.** "H = 6B/W(x) is independent of the depth x; ordering, steering and the one-level-down candidates move nothing from measured to proved." (L237-238).
19. **The index maximum is a cube.** "the index is geometric, so its maximum over the twins below a cap is the mean times ln N ~ ln s" (L228-229); LANE 10 COMPLETE

## The owner's words

1. Attributed to the owner, not quoted verbatim: "`WindowHyp`: for every `q >= 6` a twin centre `u` with `q <= u - 1` and `u + 1 < (q+1)^2` - the owner's window statement on `[q, (q+1)^2)`." (L386-387).

## Open leads

1. **H, the ladder hypothesis**: "*** OPEN *** measured at every twin lower to 10^6" (L139); "The one open lemma, in three vocabularies" (L49-55).
2. **"0.97/0.82 asymmetry unexplained"** (L185). Nothing later picks it up.
3. **Reuse residual "+5 to +7% (two to three sigma) OPEN"** (L192).
4. **"k = +-2 upper (s +- 1 - v)(s +- 1 + v) at j = +-2c - 6t^2 [new, to be excluded in the universal-list statement]"** (L272-273). Not picked up later in the document.
5. **The existential-per-level form**: "The route's one asset: the existential-per-level form - a lower bound for twins in the union of a level's ~10^16 stretches, one parameter per node - which is where a proof would have room the direct statement lacks." (L299-302). Later sections give the conditional kernel theorem AlmostAll -> ChainHyp (L342-351); no unconditional step follows.
6. **"depth 4 (~1.3 million nodes near 10^12) computing"** (L282). Later lines give "all 2,619,059 depth-4 nodes" (L298) and a sample of 30 depth-4 nodes (L306); the full depth-4 result is not reported.
7. **The certificate stops at six rungs**: "Rung 7 (96 digits) is a GNFS computation; rung 8 (190) needs ECPP and has no Lean checker." (L215-216)
8. **Effectivity**: "Every conditional theorem gives 'exists S_1, LadderHyp above S_1'; the certified prefix closes the gap only with an effective x_0." (L339-340)
9. **`F(71)`** only bracketed: "F(71) in [222, 259]" (L68-69).
10. **The field proof draft**: "the draft's one open lemma is E4." (L455). Last line of the document.
11. **Gaps from the written attempts**: "gap A-2 ... for the square window; gap C-3 ... for SixHyp at t >= 10^15" (L399-402).
12. **"canonical ladder predictions | held on nine rungs (too few to test a law)"** (L188); **"single-plug column | ... gate open"** (L172); **"s0 and the interval lengths are estimates from measured laws"** (L196).
13. **"The square ladder alone would need theta <= 1/2."** (L361)
14. "Next kernel target: the almost-all -> ChainHyp theorem." (L340) - this one IS picked up, in section 13 (L342-351); listed for completeness.
