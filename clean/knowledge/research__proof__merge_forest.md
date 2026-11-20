# research/proof/merge_forest.md

## Objects

1. Machines and counts (L22-23): "`M_0 = {5}`, `M_1 = {5,7}`, ..., `M_8 = {5..31}`, periods `P_n`, openings `O_n`, `N_n = |O_n| = prod (q - 2)`."
2. Gap of rung n (L23-25): "an ordered pair of consecutive openings of `M_n`".
3. The merge forest (L27-31): "the family of all gaps of all rungs, as intervals of the line, is a laminar family, and its Hasse diagram is a rooted forest whose roots are the rung-`n` gaps and whose leaves are the gaps of the base machine `{5}`."
4. Parents (L35-36): "the gaps of `M_{n-1}` it is the union of".
5. Order J(G) (L37-38): "the number of parents: `J = 1` is a survival, `J >= 2` a merge".
6. Birth rung b(G) and depth D(G) (L39-41): "`D(G) = n - b(G)`, the number of rungs it has survived unchanged".
7. Lineage and order profile (L42-44; L320-321): "the layer word at every rung"; "the vector `(k_5, ..., k_{q-}, J)` of ancestor counts".
8. Position identity (L46-48): "a gap of `M_n` whose left end is the column `x` has as parents the gaps of `M_{n-1}` starting at `x mod P_{n-1}` and running to `x + |G|`."
9. The construction by tiled indices (L147-158): `newpos`, order "`newpos[s+1] - newpos[s]`", tiled prefix sum.
10. Mass rank (L225): "the fraction of gaps of `M_{n-1}` strictly smaller".
11. Counterfactual family (L333-334): "teeth at `+-v_g`, `v_g` uniform in `1..(g-1)/2`".
12. Chain counts (L357, L366-367, L377): "`C_r` for the number of (copy, `r`-chain) pairs"; "`A_0` = the number of gaps of `M` divisible by `q'`, `A_d` = the number congruent to `+- d_{q'}`"; chain depth D "the largest `r` with `C_r > 0`".
13. rest and Rest(a), the frontier (L393, L413-414): "rest = the sum of the others"; "`Rest(a)` be the largest rest over gaps whose largest piece is `a`. Then `F(M + q') = max_a (a + Rest(a))`, exactly."
14. The two letters (L382): "`a = 2u_{q'}`, `b = q' - a`".

## Laws, each with its status

1. Count and length conservation (L64-68, L183-197, L514): "`N_new = (q'-2) N_old`, `sum J = q' N_old`, `sum (J-1) = 2 N_old`, `sum size = P`", "8 of 8 rungs", "proved (docs/proofs/05 (A)) + verified".
2. The branching identity (L359-360, L515): "`n_J = C_{J-1} - 2 C_J + C_{J+1}`", "8 of 8 rungs", "proved here + verified independently".
4. "`C_2 = 2 A_0 + A_d`" (L366-371, L516): "8 of 8 rungs", "proved here + verified"; values "2, 0, 6, 72, 1,088, 11,870, 243,822, 8,025,014".
5. "max order `= 1 + D_{q'}`" (L377-378, L517): "8 of 8 rungs", "proved (chain law) + verified".
6. "mean order `= q'/(q'-2)` exactly" (L336-338, L518): "8 real rungs + 21 of 21 family members at 2 rungs", "identity".
7. Laminarity (L325-329, L519): "ancestors at every layer are a contiguous run", "proved (merge law)".
8. "the record has order `>= 2` and depth 0" (L245-247, L520): "8 of 8 rungs", "corollary of `F` strictly increasing"; F = "2, 5, 7, 11, 18, 25, 34, 43, 58".
9. "`sum_{J>=2} (J-1) n_J = 2 N_old` at all 8 rungs, 0 exceptions" (L220).
10. Record decomposition (L391-396): "F(M + q') = max over gaps G of ( largest piece of G + rest of G )", order bounded by "`1 + D_{q'}` and hence, by the bare-word cap, by 6 forever".
11. "`rest(G) <= q'` for every gap would imply the budget inequality `F(M+q') <= F(M) + q'` in one line." (L398-399)
12. "`Rest(F_old) <= 7`: a gap containing the old record gains at most 7" (L425-426, L521): "8 of 8 rungs; 3, 2, 3, 7, 7, 5, 5, 2", "measured".
15. Agreement with the recursion (L448-449): "`n_1 = (q'-4) N + 2 A_0 + A_d`".
16. Forest size (L199-203): "Per period of `{5..23}` the forest has 88,710,327 nodes in seven layers"; "Layer `k` contributes `P_n N_k / P_k` nodes".
17. The real teeth: "`3a = q' -+ 1`" (L382-383).

## Regularities whose mechanism is open

1. The record's max piece fraction "stays in a band, 0.60-0.70 from rung 23 and 0.86-1.00 below it" (L267-269); it rises 0.600, 0.676, 0.698.
2. "The record's largest piece is not a record of its own rung from rung 23 on ... but IS one at rungs 7, 11, 17 and 19" (L264-266); the text says "The changeover is exactly where the record set collapses (node 5d)".
3. "The largest piece has depth 0 at 7 of 8 rungs" (L276).
4. Mass rank of the largest piece "0.333, 0.867, 0.941, 0.992, 0.9991, 0.991, 0.9990, 0.99992" (L281); "ordinary in size, extreme in rarity, and only for the largest piece" (L286).
5. "The fraction of big gaps built entirely from the old top third falls monotonically 0.89, 0.56, 0.69, 0.54, 0.47, 0.44, 0.33" (L302-303; the sequence as written).
6. The record's smallest piece "0.182, 0.389, 0.160, 0.294, 0.233 of `F_old` at rungs 17, 19, 23, 29, 31" (L304-305).
7. Real machine on the low side of its family: "`n_3` at m13: real 6, family min 0, median 20, max 56, real percentile 0.20. At m17: real 72, family min 19, median 238, max 576, real percentile 0.20." (L339-341). Section 3.1 gives a mechanism through `A_d` and the letters (L381-387).
8. "`F` itself: real 11 against family 10-18 (percentile 0.15) at m13; real 18 against 15-25 (percentile 0.325) at m17." (L342-343)
9. "`Rest(F_old)` = 3, 2, 3, 7, 7, 5, 5, 2 ... the value falls at the top three (5, 5, 2)" (L425-426).
10. The frontier peaks at "`a / F_old`" = 0.600, 0.676, 0.581 and 0.698 (L416-420); "The curve rises to the record at `a = 25` and `a = 30` and then collapses" (L434); "Why it collapses is not shown here" (L439).
12. "The record's own lineage is unique among the 59,940 big gaps at m23." (L322-323)

## Construction arguments

1. Fixed branching budget (L52-60): "Each old opening is struck by `q'` in exactly two of the `q'` copies ..., so exactly `2 N_{n-1}` junctions are made per period of `M_n` ...: the total branching of a rung is fixed at `2 N_{n-1}` before any tooth is chosen. What the teeth decide is only how that fixed budget is distributed".
2. Forest from the merge law (L27-31): "every gap of `M_n` is a union of consecutive gaps of `M_{n-1}`, so the rung-`n` partition is coarser than the rung-`(n-1)` partition".
3. Shape fixed by ratios (L202-203): "Layer `k` contributes `P_n N_k / P_k` nodes, so the forest's whole shape is fixed by the `N/P` ratios."
4. Record born fresh (L245-247): "`F` is strictly increasing ..., so a record can never be a survival".
5. Laminarity (L325-329): "Because the merge law merges consecutive gaps, the ancestors of a gap at any layer are a CONTIGUOUS run of that layer's gaps."
6. Branching identity (L354-360): "A gap of `M + q'` of order `J` has exactly `J - 1` struck interior openings, and they are consecutive openings of `M`. So it contains exactly `max(J - r, 0)` chains of `r` consecutive struck openings".
7. The family's tail (L380-387): "The real teeth have `3a = q' -+ 1`, so `a` is about `q'/3` and the letters are never small sizes; a family member with `v_g` near `(g-1)/2` has `a = 1`, so `A_d` picks up `m(1)` and the triple fusions multiply."
8. Largest piece plus rest (L391-399): "The largest piece is a gap of `M`, so it is at most `F(M)`".
9. The frontier (L434-440): "the reason a bigger `a` cannot be used is that `Rest(a)` collapses there. Why it collapses is not shown here". LANE 12 COMPLETE

## Open leads

1. L439-440: "Why it collapses is not shown here: that is the child this branch names."
2. L485-491: "Child named ...: why does `Rest(a)` collapse as `a` approaches `F(M)`? ... This is 5b's adjacency repulsion (the suppression law) asked at the top of the spectrum and with the chain law attached, which is a combination no branch on the tree has taken."
3. L405: "the live residual is not a bound on `rest` alone but on the pair (largest piece, rest)."
6. L173-174: "(The m29 start 278,620,515 is also the run that node 2g.i.a recorded as the one no local certificate could reach.)"
7. L299-300, L317-318: table cells left "--" at rungs 29 and 31 (pieces in the old top third; distinct full lineages; distinct parent words; the record's lineage multiplicity).
8. L277-279: "Over ALL big gaps the same statistic is 0.5940 at m29 and 0.6086 at m31, so on this the record sits at the top of an ordinary tendency rather than outside it."
