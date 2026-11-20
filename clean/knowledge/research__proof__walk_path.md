# research/proof/walk_path.md

## Objects

1. The machine, column and strike: "The machine is `M = {5..q}` ... Column `k` carries the pair `(6k-1, 6k+1)`. Gear `g` **strikes** `k` iff `g | 6k-1` or `g | 6k+1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`" (L28-30).
2. k_0: "`k_0 = (q^2-1)/6` is the column carrying `q^2`" (L32).
3. The path, the landing, L, the offset: "The **path** is the sequence of columns `k_0, k_0+1, ..., k_0+L`, where `k_0+L` is the first opening at or after `k_0` (the **landing**); `L` is the **walk length**. Columns are indexed along the path by the **offset** `i`" (L32-35).
4. A gear on the path: "each gear contributes exactly **two arithmetic progressions in `i`, of common difference `g`, whose two phases are `d_g = 2 u_g` apart and are fixed by `q^2 mod g`, i.e. by `q mod g`**" (L44-45).
5. The part inventory A-K (table L54-66): A the tooth rule, B the two arcs, C the start phase (W1), D the square gate (W2), E the anchor's fixed pattern, F the transfer gears, G the layer/shadow law, H the gear-5 lock, I the merge law, J the chain law, K the character constraint.
6. d: "the path starts ON a tooth of the top gear, whose next strike is `d = 2u_q mod q` offsets on" (L58).
7. What counts as a rule: "(i) a statement about positions or residues, not a rate; (ii) an exact exception count over a stated range; (iii) uniform in `q`. A density, a fitted curve or an average is not a rule." (L73-75).
8. lambda(i): "`lambda(i) = sum_g 2 chi_g(i)/(g-1)` with `chi_g(i)` = the number of the two targets `-6i, 2-6i` that are nonzero quadratic residues mod `g`" (L101-102).
9. Depth, smallest striker, letter, word, sole striker: "3.299 strikes per path column" (L269); "smallest-striker letters" (L272); "sole strikers: median 3, max 36" (L275); a path's "word" (L404).
10. The bucket vector: "`b_g(i)` = offsets from the current column to gear `g`'s next strike" (L281); the "nearest-tooth gear" (L284); the "stopper gear at the landing" (L294).
11. The six {5,7} skeletons: "exactly **six** possible `{5,7}` skeletons, one per quadratic residue class mod 35. Each leaves the same 15 of every 35 offsets open" (L237-238).
12. FREE and REAL re-phasing: "moving the phase to any of the `g` classes versus moving `q mod g` to any of the `g-1` nonzero classes" (L316-317).
13. The layer nest and fusion count: "the **fusion count** (pieces joined by the largest gear that removes an interior survivor)" (L332).
14. The minimum blocking set: "the **minimum blocking set** of the path (exact branch and bound for `L <= 40`, greedy above, 667 paths)" (L339-340).
15. Left extension and the containing stretch: "the path is the **right tail** of a maximal blocked stretch"; "left extension `e`" (L345-348).
16. Tooth-start walks: "walks under `{5..q}` started from up to 150 tooth columns of gear `q` inside its own window" (L362-363).
17. The quadratic-residue sub-torus: "each gear's phase is confined to `(g-1)/2` of `g` classes - the sub-torus of density `prod (g-1)/2g` (0.008 over the first six gears alone)" (L459-460).

## Laws, each with its status

1. Part A, the tooth rule: "**PROVED**, kernel (`TwoTeeth.kill_period`, docs/proofs/02)" (L56).
2. Part B, the two arcs: "**PROVED**, kernel (`TwoTeeth.kill_spacing`, `AnchorChain.neighbour_of_hit`)" (L57).
3. Part C, the start phase (W1): "`k_0 = -u_q (mod q)` ... **PROVED** (elementary, self_feeding N1); the consequence *`L < d`* is **MEASURED** (1 exception in 667, `q = 53`)" (L58).
4. Part D, the square gate (W2): "**PROVED given `L < d`** (self_feeding N2); rests on C's measured half" (L59).
5. Part F, the transfer gears: "the admissible carriers are exactly `{7,17,31}` ... **PROVED** (self_feeding N3, elementary congruence)" (L61).
6. Part G, the layer/shadow law: "**PROVED**, kernel (`Gear.R_eq_zero_of_below_sq`, docs/proofs/15)" (L62).
7. Part H, the gear-5 lock: "**PROVED** (node 5g, five-case proof)" (L63).
8. Part I, the merge law: "**PROVED**, kernel (`MergeLaw.interior_gap_mod`, docs/proofs/05)" (L64).
9. Part J, the chain law: "**PROVED**, kernel (`AnchorChain.chain_law`)" (L65).
10. The sweep: "every prime `q` = 5..20000 (2,260 paths, 88,677 path columns)" (L183); "Landings: all 2,260 verified twin pairs by deterministic Miller-Rabin"; "Walk length over the sweep: min 1 (only `q = 5`), median 25, max **402 at `q = 8699`**" (L193-195).
11. N-W1 (the anchor's two path patterns): "For every prime `q >= 7`, gear 5 strikes the path at the offsets `= 1` and `= 4 (mod 5)` when `q = +-1 (mod 5)`, and at `= 1` and `= 3 (mod 5)` when `q = +-2 (mod 5)` ... Exceptions over 2,259 paths: **0**" (L411-414). Mechanism given at L464-467.
12. N-W2 (the length residue law): "`L != 1 (mod 5)` always, and `L mod 5 in {0,2,3}` when `q = +-1 (mod 5)`, `L mod 5 in {0,2,4}` when `q = +-2 (mod 5)`; and `L >= 2` for every `q >= 7`. Exceptions over 2,259 paths: **0**" (L416-418).
13. N-W3 (the fifteen-class law): "`L mod 35` lies in the 15-element set fixed by `q^2 mod 35` ... Exceptions over 2,258 primes `q >= 11`: **0**" (L420-421); sets at L241-248.
14. N-W4 (the offset character law): "it requires `-6i` or `2 - 6i` to be a quadratic residue mod `g`. Exceptions over `q = 5..499`, all gears, offsets `< 80`: **0**" (L423-425). Consequence measured: "Spearman 0.9985, values within 2%" (L426). Landing histogram as written: "0 landings on the 8 highest-lambda offsets, 500 on the 8 lowest" (L159, L427) and "the eight of highest `lambda` (16, 46, 71, 51, 41, 56, 79, 31) take **1**" (L225).
15. P4 gate: "every gear other than `q` striking offset 0 is `+-1 (mod 8)` ...
16. N-W5 (the top gear does not shape its own path): "The top gear is the smallest striker of no column of its own path except offset 0 ... Exceptions over 2,260 paths: **0**, *including* `q = 53`" (L429-431). Mechanism given at L469-475; said to be "from the layer law" (L530).
17. Square-gate cases: "The top gear is the smallest striker of offset 0 at 451 of 2,260 paths, exactly the square-gate cases (`q^2-2` prime, 20.0%)" (L252-253).
18. Part G on the path, measured: "9,690 of the 88,677 path columns (10.93%) have their smallest striker above `sqrt(q)`; **1,995 of 2,260 paths (88.3%) contain at least one such column** ... The walk under gears `<= sqrt(q)` alone equals the true walk at only 463 of 2,258 primes ...; under gears `<= q/2` at 1,664 of 2,258" (L259-263).
19. The blocker sequence, measured: "depth histogram 1: 11,559 (13.0%), 2: 20,970, 3: 19,566, ..."; "**both members struck by different gears 62,982 (71.0%)**" (L270-277).
20. The bucket vector, measured over 19,410 steps: "the distance to the nearest tooth is **1 at 18,734 steps, 2 at 639, 3 at 33, 4 at 3**" (L286); at the landing "its smallest entry is 1 at 2,239 of 2,260 paths and 2 at the remaining 21, never more, and every distance-2 landing is `= 2 (mod 5)`" (L290-291); "distance `>= 3` is forbidden by the alignment law, docs/proofs/04" (L292); top gear "the farthest of all gears at the landing at 49.4% of paths and in the farthest decile at 91.0%" (L297-298).
21. N-W8 (sensitivity is exactly the sole strikers): "Re-phasing one gear shortens `L` only if that gear is a sole striker of a path column (0 of 13,861 cells otherwise), and a gear has no lengthening phase only if it is a sole striker (0 of 155 cells otherwise)" (L443-445); table L304-310; "every gear of the machine has **some** phase that changes `L` | 13,861 | 0" (L306).
22. N-W7 (the character constraint priced): "max `L` over phases, mean over cells | **39.18** | **33.93**" (L322); "**13.4% of the reachable maximum walk length at the top**" (L325).
23. The layer nest, measured: fusion count "**2 at 2,234 paths and 3 at 25**, never 4 or more" (L333); minimum blocking set "min 1, median **9**, max **43**; `mincov / L` median 0.45; it equals the set of sole strikers at only 7 of 667 paths" (L340-341).
24. The path inside its stretch, measured: "`k_0 - 1` is open ... at **73 of 2,260 paths (3.2%)**"; "left extension `e`: median 26"; "`e/(e+L)`: median **0.487**" (L347-349).
25. N-W6 (the square start is a long start): "median percentile 0.600 over 412 machines, mean ratio 1.243, and length-1 walks occur at 4.80% of tooth starts and at **none** of the square starts" (L434-436).
26. L by q^2 mod 35, measured (table L375-382): medians 30, 27, 27, 27, 22, 24. "A spread of 1.36x in the median and 1.19x in the mean, with **no rule**" (L384).
27. Interactions used, counted over 667 paths: "gears striking two or more path columns ... number median **8**, max 79, i.e. a median of **2.9% of the machine**"; "The merge law is used exactly once per path: ... a **two-piece fusion at 2,234 of 2,259 paths** and a three-piece fusion at 25" (L498-502).
28. The first unproven interaction, as stated: "for every prime `q`, the `2 pi(q)` progressions do **not** cover a run of `d = 2u_q` consecutive offsets starting at offset 1" (L521-522). Status: "W1's measured half `L < d`" (L524).

## Regularities whose mechanism is open

1. L < d: the walk "lands on a twin before that gear's next tooth at every prime from 59 to 4999 (one exception, 53)" (L8-9); "**MEASURED** (1 exception in 667, `q = 53`)" (L58). Named "the first unproven interaction" (L517).
2. The fusion count is "**2 at 2,234 paths and 3 at 25**, never 4 or more" (L333). Cross-referenced to R3.h, "reached here from the walk side" (L334); mechanism: open here.
3. "the bucket vector's smallest positive entry never exceeds 4 anywhere on any path" (L287). mechanism: open for the bound along the path.
5. N-W6 beyond its first-column part: square starts sit at "median percentile 0.600", "ratio 1.243" (L368-370). The document derives only the length-1 part from gear 5 ("That one line is N-W1, N-W2 and half of N-W6", L467).
6. N-W7: "the half it cannot reach is the half that makes long walks" (L441). The price 39.18 against 33.93 is measured; why the unreachable half is the long half is not derived.
7. "`k_0`'s position in its own stretch, `e/(e+L)`: median **0.487**" (L349).
8. "the layers at which the survivor set's largest gap reaches the lower machine's own record `F_g` are gears 5 and 7 only" (L336-337). "noted, not re-derived" (L337-338).
9. The top gear is "the farthest of all gears at the landing at 49.4% of paths and in the farthest decile at 91.0%" (L297-298); its own entry "median 4,034 and minimum 1" (L295-296).
10. The minimum blocking set: "median **9**, max **43**; `mincov / L` median 0.45" (L340).
11. "**both members struck by different gears 62,982 (71.0%)**" and "mean depth 3.30" (L277, L477-478): "the machine has three strikers per column to spare and still stops after 25 columns" (L480-481).

## Construction arguments

1. The path is a function of residues: "each gear contributes exactly **two arithmetic progressions in `i`, of common difference `g`** ... the whole path is a function of the residue vector `(q mod g)_{g <= q}` alone" (L44-48).
2. The character constraint: "Because `q^2` is a quadratic residue mod every gear `g < q`, gear `g`'s phase pair is drawn from only `(g-1)/2` of the `g` possibilities. Equivalently gear `g` can strike offset `i` at all only if `-6i` or `2 - 6i` is a quadratic residue mod `g`." (L205-207); "The path from a square is therefore **not a generic walk**" (L460-461).
3. The anchor's forced strike: "`q^2 = 1` or `4 (mod 5)` and the two targets at offset 1 are `-6 = 4` and `-4 = 1`, so whichever of the two the square is, one of them is hit: **offset 1 is blocked for every `q`**" (L465-466). Carried to N-W1, N-W2, N-W3.
4. The six skeletons: "Adding gear 7 (`q^2 = 1, 2` or `4 mod 7`) gives exactly **six** possible `{5,7}` skeletons ... Each leaves the same 15 of every 35 offsets open" (L237-238).
5. The top gear cannot shape its own path: "`6k_0 = q^2 - 1 = -1 (mod q)`, so the path starts on a tooth and the next tooth is `d = 2u_q` on ... for `q` to be the smallest striker of a later column, that column's member must be `q m` with `m` free of primes below `q`, hence `m >= q + 2`, which is `d` further on again. So the top gear cannot shape its own path at all" (L469-474).
6. Two teeth cannot do three jobs: "a gear that is the sole striker of three or more path columns in three distinct classes mod `g` cannot both keep them blocked and block the landing with only two teeth, so its maximum over phases is `L` itself" (L312-314).
7. The path is a right tail: "`k_0` is always blocked (by `q`), so the path is the **right tail** of a maximal blocked stretch" (L345).
8. Why it stops: "The landing is the first offset that every one of the `2 pi(q)` progressions misses. The certificate that the columns before it are covered needs a median of **9** gears and up to 43 ..., and 11% of the covered columns are covered only by a gear above `sqrt(q)`. So the covering is genuinely high order and genuinely uses the large gears." (L483-486).
9. From the parts to L: "An order-`k` law ... can certify that a *given* set of `k` gears covers a run, but the run the path actually needs covered requires a minimum of median 9 and up to 43 gears, and that number grows with `L`" (L507-509). The exact stop, L517-525: "Everything of order one and order two on the list above is proved. The first statement on the way from the parts to `L` that is open is the **joint covering statement of unbounded order**: for every prime `q`, the `2 pi(q)` progressions do **not** cover a run of `d = 2u_q` consecutive offsets starting at offset 1. That is exactly W1's measured half `L < d`, and it is the first step in the chain that no composition of the proved pairwise laws reaches".
10. The distance-2 landings: "every distance-2 landing is `= 2 (mod 5)` (gear 5 owns a flank, N6/5g; distance `>= 3` is forbidden by the alignment law ...)" (L291-292).

## The owner's words

2. "The owner's organising question for this branch, verbatim: 'How does the machine build the path, what parts of the machine contribute to the shape of the path, are those parts of the machine measured individually and understood and proven, and if they are, then work on figuring out how to prove their interactions' involvement in the path-shape.'" (L11-16).
3. The direction is cited without naming the owner.

## Open leads

1. N-W7 as a lead: "the character constraint is the first measured way in which the *real* machine is provably weaker than its counterfactual family, and it weakens it in the right direction (shorter maximal walks). Not picked up in this document.
2. The joint covering statement L < d (L517-524): named as the first unproven statement; no next step is given.
3. The N-W4 gate was run on "`q` = 5..499", offsets below 80 only (L185, L424-425).
4. One-gear re-phasing was run on "`q` = 5..997 (166 paths, **13,861 gear cells**)" (L187); the no-lengthening recount on "`q <= 300`", "155 cells" (L310).
5. "78 paths hit the probe wall at `e = 128`" (L351): the left extension is truncated there.
6. The minimum blocking set is "exact branch and bound for `L <= 40`, greedy above" (L339).
7. The table row for q = 8699 has "(longest walk in range)" in the sole-strikers cell and "-" for the stopper (L401).
8. "the bucket vector's smallest positive entry never exceeds 4" (L287): no continuation.
9. The square gate (part D) is "**PROVED given `L < d`** ...; rests on C's measured half" (L59).
10. The landing histogram's count on the eight highest-lambda offsets is given as 0 (L159, L427) and as 1 (L225).
