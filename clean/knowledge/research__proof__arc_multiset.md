# research/proof/arc_multiset.md

## Objects

- D09.a.1 **Short arc, long arc** (L22-23): "Separation `d_g = 2 u_g = 3^{-1} (mod g)`; **short arc** `a_g = min(d_g, g - d_g)`, so `3 a_g = g -+ 1`; **long arc** `g - a_g`."
- D09.a.2 **Run, span** (L23-25): "A **run of length `L`** is `L` consecutive struck columns; its **span** is `S = L + 1` (the two bounding columns of a maximal run are open)."
- D09.a.3 **F(A)** (L25-26): "`F(A)` = the smallest `L` no phase assignment of the gear set `A` can cover = the record span of `A` over its own full period".
- D09.a.4 **A(K)** (L26-27): "`A(K)` = `max{F(A) : |A| = K}` over all sets of `K` primes `>= 5`."
- D09.a.5 **Arc content `(a, 2a + e)`; covering coordinates `(a, e)`** (L32-35, L335-337): "writing `g = 3a + e` with `e = +-1`, a gear's complete arc content is the pair `(a, 2a + e)`. Twin gears share `a` and differ in `e`"; "the covering coordinates of a gear are `(a, e)`".
- D09.a.6 **Big at L / small at L** (L37-38): "A gear is **big at `L`** if `g - a_g >= L` and **small at `L`** otherwise."
- D09.a.7 **Item list, types `domino(a)`, `single`** (L47-50): "every prime `p` with `p - a_p <= L-1` (concrete, multiplicity 1); for each even `a < L` the type `domino(a)` with multiplicity the number of primes among `3a-1, 3a+1` that are prime and big at `L` (0, 1 or 2); and one type `single` (`arc >= L`) with multiplicity `K`."
- D09.a.8 **De-twinned machine D(K)** (L54-57): "walk the gears upward and replace any gear whose arc is already used (the larger member of a twin pair) by the next prime with a new arc ... gives exactly `D(K)` = one gear per arc, the smallest prime realising each of the `K` smallest arcs: `5, 11, 17, 23, 29, 37, 41, 47, 53, 59, ...`".
- D09.a.9 **Twin tax** (L82, L244): the supposed loss of the real machine from duplicated arcs, measured by `F_real/A(K)` and `F_real/F_D`.
- D09.a.10 **Matching form, hole set H, maxpairs** (L221-223): "`G` covers `L` columns iff some phase assignment of `small` leaves a hole set `H` with `maxpairs(H, arcs(big)) >= |H| - |big|`, where `maxpairs` is the largest number of disjoint hole pairs whose distances form a sub-multiset of the big gears' arcs."
- D09.a.11 **dom(a)** (L191-192): "the item is a bare domino of arc `a`, realised by the prime `3a -+ 1` that is big at that level."
- D09.a.12 **Relaxations B1, B2, B3** (L342-346): "`B1`: any two columns of the run, or one (hole COUNT only). `B2`: any two columns at an even distance ... `B3`: any two columns at a distance `a` with `3a -+ 1` prime, unlimited multiplicity. `A`: the truth".
- D09.a.13 **Level-2 hole-distance dictionary** (L367-369): "at each `L`, the minimum number of holes and, when that minimum is 2, the distances those two holes can be at."
- D09.a.14 **Tiler; tiler function h_S(L)** (L66, L469, L602-604): "the small gears are periodic tilers, not dominoes"; "let `h_S(L)` be the least number of columns of a run of `L` consecutive columns that `S` leaves unstruck, minimised over phases."
- D09.a.15 **Window W** (L165): "`W = (p_{K+1}^2 - 1)/6` is the window the open lemma asks `A(K)` to stay below."
- D09.a.16 **Record word, letters** (L413-416): "the columns of the run that no gear of `M = {5..q}` strikes are the interior `M`-openings `q'` must strike, the word is the `M`-gaps around them, and the letters are the differences of those interior openings (... the letters of `g` are `a = 2u_g` and `b = g - 2u_g`)."
- D09.a.18 **Number of duplicated arcs** (L277-278): "the number of duplicated arcs (= the number of twin pairs the set contains)."

## Laws, each with its status

- D09.b.1 **Arc law** (L29-35, L463, L659): "`3 a_g = g -+ 1`, so `a_g` is even and the long arc is `2 a_g -+ 1`". Status: "PROVED (recorded; the even/long-arc form written here)".
- D09.b.2 **Umbrella bound** (L464): "every gear with long arc `< S + 2` strikes a span-`S` stretch". Status: "PROVED (recorded, `flank_walk.md`)".
- D09.b.3 **Type lemma** (L40-45, L465, L658): "If `g - a_g >= L` then `g > L - 1`, each residue class of `g` meets the run at most once ... So the family of subsets of `{0..L-1}` the gear can realise is exactly `{} u {{i, i+a} : i + a <= L-1} u {{i} : i < a or i >= L - a}` with `a = a_g` - a function of `a_g` alone." Status: "PROVED here, elementary".
- D09.b.4 **Type reduction** (L47-52, L466): "at each `L` the infinite prime pool has finitely many item types". Status: "PROVED here, from the type lemma".
- D09.b.5 **Matching identity** (L221-228, L467, L660): Status: "PROVED here (the \"one big gear always takes one hole\" step), VERIFIED 223/223"; "223 (gear set, level) instances, 0 disagreements" (L235).
- D09.b.7 **A(K)** (L156-157, L468): "2, 5, 7, 16, 22, 28, 37, 45, 68, 88, 101, 115" at K = 1..12. Status: "MEASURED exact, `K <= 12`, over all primes; cross-checked". "`A(13) >= 137` by exhibited covers" (L166-167).
- D09.b.8 **Open lemma on the record** (L172-176, L470, L666): "`A(K) < (p_{K+1}^2 - 1)/6` holds at every `K <= 12` with a margin of a factor 2.7 to 3.8, and the ratio `A/W` is FLAT (0.264 to 0.367 over `K = 4..12`, no trend)." Status: "MEASURED true, `K <= 12`".
- D09.b.9 **A/F** (L160, L177-182): "1.45, 1.22, 1.12, 1.09, 1.05, then rises to 1.17 at `K = 9`, is exactly 1.00 at `K = 10`, then 1.11 and 1.12"; "`A(K) >= F({5..p_K})` ... equality at `K <= 3` and `K = 10`" (L667). Measured exact.
- D09.b.10 **K = 10** (L180-182): "the real machine `{5..37}` is an optimal 10-gear blocker: no ten primes anywhere block more than 87 consecutive columns, and `{5..37}` blocks exactly 87." Measured exact (MILP).
- D09.b.11 **Optimal sets and their arcs** (L194-207): every optimum from K = 2 up contains `5, 7`; table of optimal sets K = 4..10 with duplicated-arc counts 1, 1, 1/2, 3, 3, 2, 3/4.
- D09.b.12 **Twin tax table** (L246-267): `F_real/A(K)` = "0.69, 0.82, 0.89, 0.92, 0.96, 0.85, 1.00, 0.90"; "De-twinning LOWERS the record at every rung, by a factor rising from 1.10 to 1.70" (`F_D` exact for K = 4..9).
- D09.b.13 **Duplicated arcs help** (L300-303, L662): "The mean record is monotone increasing in the number of duplicated arcs at every `K`, with no exception (5 gear counts, 16 duplication classes, 5,383 gear sets). The maximum is attained at 1 to 3 duplicates at every `K` and never at 0". Measured exhaustive, K = 3..7, pools to 61.
- D09.b.14 **Short-arc multiset and F** (L317-327, L663): "At `K = 3` the short-arc multiset determines `F` exactly - 146 out of 146"; K = 4: 271/389 constant, max spread 3; K = 5: 146/256, max spread 5 ("`{7,11,17,29,47}` with `F = 9` and ... `{5,13,19,31,47}` with `F = 14`").
- D09.b.15 **Sign-complement extremes** (L328-333): "In all 16 largest-spread rows reported (8 at `K = 4`, 8 at `K = 5`) the minimising and maximising sets are obtained from one another by swapping each gear for the other member of its twin pair wherever that partner is prime". Measured, 16 of 16.
- D09.b.16 **Relaxation ladder** (L348-359): `A, B3, B2, B1` = 7/10/10/11, 16/16/16/16, 22/23/23/23, 28/28/28/30, 37/37/37/37, 45/50/50/50 at K = 3..8; "`B2 = B3` at every `K` and `B1 = B2` at four of six." Exact by MILP.
- D09.b.17 **Hole-distance dictionary** (L371-379): tables for small parts `{5,7}`, `{5,7,11}`, `{5,7,11,13}`, `{5,7,11,13,17}`; "exact by enumeration of all phase assignments".
- D09.b.18 **A(3) = 7 by the dictionary** (L392-396): "`{5,7}` leaves at best two holes, at distance 1, 2 or 5 only, and a big gear can join two holes only at an even distance that some prime realises - which leaves distance 2 alone, offered by 5 and 7 and by no other prime, and both are already spent. So no three primes block 7 columns." Status: "a complete proof of this shape".
- D09.b.19 **Sixth-gear prediction** (L397-409, L669): "`F({5..17, g}) = 28` iff `a_g = 18` (i.e. `g = 53`), else 25 or 26 | primes 23..89 | 16 gears | exact, 1 hit".
- D09.b.20 **Record letters** (L418-432, L664): "every record letter is `a_{q'}` or `b_{q'}` | rungs `5->7` .. `29->31` | 8 rungs, 11 letters | exact (the word grammar)"; "the record uses the SHORT arc at every rung that has a letter at all, and the long arc appears only where the word has three interior openings (m23)".
- D09.b.21 **Twin vs non-twin increments** (L440-455): "Twin rungs: `inc/q'` in [0.279, 0.484], mean 0.374. Non-twin: [0.073, 0.811], mean 0.364." 5 twin rungs, 9 non-twin, to m59.
- D09.b.22 **Budget on the record** (L665): "`F(q') - F(q) <= q'` (the budget) | rungs to m59 | 14 | exact, from the recorded ladder".
- D09.b.23 **A(7) cross-check** (L138-140, L668): "no 7 primes below 80 block 37 columns ... 77,520 subsets | exact, 0 covers".
- D09.b.24 **Tiler function status** (L469): "MEASURED for initial segments to `L = 22`; NO bound proved".
- D09.b.25 **Shared arc iff twins** (L473): "domino + arc law (two gears share a short arc iff they are twins, r48 R4)". Listed as an interaction "already proved and used".
- D09.b.26 **Gates** (L130-145): F ladder "2, 5, 7, 11, 18, 25, 34, 43, 58" reproduced; `A(1..6) = 2, 5, 7, 16, 22, 28` reproduced by DFS and MILP; `A(9)` witness `coverable(67, ...) = True`, `coverable(68, ...) = False`; `A(7)`, `A(8)` optima re-tested.

## Regularities whose mechanism is open

- D09.c.1 (L172-173, L528) "`A(K)/W(p_{K+1})` is flat at 0.26-0.37 over `K = 4..12`", "no trend". mechanism: open.
- D09.c.2 (L180-182, L685-687) `A(10) = F({5..37}) = 88`: "The only gear count at which the real machine is an optimal blocker. Is `K = 10` an accident of the prime list, or does equality recur?" Unexplained.
- D09.c.3 (L453-455) "the twin rungs are the REGULAR ones (range 0.205), and every extreme of the ladder - the 0.811 at `31 -> 37` and the 0.073 at `37 -> 41` - is a non-twin rung (range 0.738)." mechanism: open.
- D09.c.4 (L430-432) "the record uses the SHORT arc at every rung that has a letter at all". The long arc at m23 is assigned to "the grammar's alternation"; mechanism: open for the short-arc use.
- D09.c.5 (L328-333) "The two extremes are sign-complementary" in all 16 largest-spread rows. Described via `g = 3a + e`; which sign pattern maximises is left as a child (L683-684).
- D09.c.6 (L356) "`B2 = B3` at every `K`" (prime-realisability of an even distance worth 0 columns at K = 3..8). Stated; mechanism: open.
- D09.c.7 (L665) "`F(q') - F(q) <= q'` (the budget)" at 14 rungs to m59, 0 exceptions.
- D09.c.8 (L205-206) "Every optimum from `K = 2` up contains the twin pair `5, 7`". Covered by the one-line mechanism "buying cheap" (L305-308); no proof.
- D09.c.9 (L434-436) "The m31 word `25 + 10 + 23` is the m29 word `10 + 10 + 23` with the leading 10 replaced by 25 - the same letter, the same right flank, a longer left flank." Observed; cited to `separability.md` (L574-575) as "the m31 record class as the resistant m29 run".
- D09.c.10 (L177-180) `A/F` "oscillates" (1.45 .. 1.05, 1.17, 1.00, 1.11, 1.12). mechanism: open.

## Construction arguments

- D09.g.1 Type lemma (L40-45): "If `g - a_g >= L` then `g > L - 1`, each residue class of `g` meets the run at most once, and consecutive teeth of `g` are at distance `a_g` on one side and `g - a_g >= L` on the other. So the family of subsets ... the gear can realise is exactly ..." Proved. Stops for the route at L502-504: "But the record is not made by dominoes. Relaxing every domino to \"any two columns anywhere\" ... lengthens the best `K`-gear run by between 0 and 5 columns out of 45."
- D09.g.2 One big gear always takes one hole (L225-228): "a gear of arc `a` covers hole `i` by the legal singleton `{i}` when `i < a`, and otherwise (`i >= a`) by the pair `{i-a, i}`, whose left column is already covered. So only the PAIRS are constrained, and they are constrained by the arc multiset alone." Complete.
So no three primes block 7 columns." Complete at K = 3.
- D09.g.5 Dictionary forces the fourth gear (L383-388): "with `{5,7,11}` at a hole-minimal phasing the fourth gear must supply distance 6, and among all primes only 17 and 19 have an arc equal to 6 ... and why the gear's size is irrelevant." Complete at that level.
- D09.g.6 Dictionary predicts the sixth gear (L397-409): "5 and 7 are odd, so the sixth gear must span 18, and the only prime with arc 18 is 53". Confirmed by the sweep.
- D09.g.7 Duplication = buying cheap (L305-308): "a duplicated arc is a twin pair `3a-1, 3a+1`, and a twin pair is the smallest possible pair of gears carrying that arc, so a set that duplicates arcs is a set of small gears, and small gears are periodic tilers whose strikes are dense." Given as "Mechanism, in one line"; no proof.
- D09.g.8 De-twinning (L263-267): "makes the machine a strictly worse blocker, because the gears it removes (`7, 13, 19, 31, ...`) are the small tilers and the gears it puts in their place (`17, 23, 29, 37, ...`) are larger."
- D09.g.9 Small part decides (L361-363): "the whole of `A(K)` is decided by the SMALL part - by how few columns `k` tiler gears can leave unstruck in a run of `L`. The arc multiset is not the lever."
- D09.g.10 Tiler lemma (L602-607): "`A(K) <= max{ L : some k-subset S of the primes has h_S(L) <= 2(K-k), for some k <= K }`".
- D09.g.11 Long arc in the record (L430-432): "the long arc appears only where the word has three interior openings (m23), where the grammar's alternation forces it." Stated; stops there.
- D09.g.12 Twin rung (L434-438): "So the twin rung does gain a gear without gaining an arc, and the record does reuse the letter-sized piece. But that does not make the increment special". Stops there (increment table).
- D09.g.14 Twin gears' arcs (L32-35): "Twin gears share `a` and differ in `e`, hence their LONG arcs differ by 2. (r48 says twin gears are interchangeable; that is true only where the long arc is invisible.)" Complete.
---

## The owner's words

Nothing is attributed to the owner by name. Items attributed to "the brief" (author not named in the document):

## Open leads

- D09.f.1 (L675-680) Child: "**The tiler function `h_S(L)`** ... Measured only for initial segments to `L = 22` ... First questions: is `h_{5..p_k}(L)` the minimum over all `k`-sets (the initial segment being the densest striker), and does `h` grow linearly in `L` once `L` passes the top gear?" Also L474-477: "nothing on the tree bounds `h_S(L)` below for a general prime set `S` ... That is the next child, and it is not an arc question."
- D09.f.2 (L681-684) Child: "**The sign coordinate `e`.** ... Which sign pattern maximises `F`, and does the real machine (which takes BOTH signs wherever a twin pair exists) sit at the maximum or the middle?"
- D09.f.3 (L685-687) Child: "**`A(K) = F({5..p_K})` at `K = 10`.** ... Is `K = 10` an accident of the prime list, or does equality recur? Cheap to test at `K = 13..16` with the MILP."
- D09.f.4 (L165-168) "`A(13) >= 137`" only; search stopped when the lane closed.
- D09.f.5 (L256-258) `F_D` at K = 10, 11 "left blank".
- D09.f.6 (L140-142) K = 8 brute-force cross-check incomplete.
- D09.f.7 (L595-600) "The open lemma is now `A(K) < (p_{K+1}^2 - 1)/6` ... it is the formulation face A does not forbid." Remains open.
- D09.f.8 (L453-455) Twin rungs "the REGULAR ones". Not picked up.
- D09.f.9 (L12-13) "result outputs, untracked".
