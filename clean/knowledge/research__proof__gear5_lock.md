# research/proof/gear5_lock.md

## Objects

1. Column `k = (6k-1, 6k+1)`; gear `g` strikes `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`; machine `M = {5..q}`; period `P = prod g`; "an opening is a column no gear strikes; F(M) = the longest gap between consecutive openings (max-gap convention, wrap included), so the record STRETCH is the F-1 blocked columns between them" (L24-28).
2. The window at rung `q`: "the columns (q/6, W], W = (q'^2-1)/6 with q' the next prime; a stretch is a sliding run; the window is the certified range and never a sliding run" (L28-29).
3. Coverage `c_g(s, L)`: "the columns of the stretch that gear g strikes, counted once per gear per column" (L37-38).
4. Maximal coverage `m_g(L)`: "max over the g phases r of c_g(r, L)" (L39).
5. Ratio `r_g = c_g/m_g`; a gear at `r_g = 1` is "at coverage maximum" (L44).
6. Sole column (= hinge): "a column of the stretch struck by exactly one gear of M. Its striker is the hinge gear"; min-strikers of a stretch (L45-47).
7. Waste `w_g`: "the number of gear g's strikes inside the stretch that land on columns with two or more strikers" (L48-49).
8. The 1:2 tooth split: "the two teeth of every gear split its circle into arcs of about g/3 and 2g/3" (L40-42).
9. Theory A, "greedy from the bottom": a fixed profile `rho(rank)` (L51-57).
10. Theory B, the hinge (L91); `g_h` "the largest hinge gear of the window's longest stretch" (L101); the long arc `2 g_h/3` (L111-115).
11. Pseudo-twin: "a column of the window struck by exactly one gear g is a column (p, g^a m) with p and m prime and m > q" (L95-96).
12. Runner-up stretches: "the next two DISTINCT gap lengths" below the record (L71, L169-171).
13. The phase baseline `share_max(g, L)`: "the share of the g phases attaining m_g(L)" (L182-183).
14. The classification "AT MAX / FORCED DEFICIT (no phase attains m_g while still striking the columns only g strikes) / FREE DEFICIT (such a phase exists, so the gear could have had both)" (L193-195).
15. The overlap sum `c_g - L` (L229).
16. The twin slot named by the start opening's residue mod 5: "k = 0 mod 5 gives 29|31, k = 2 gives 11|13, k = 3 gives 17|19; k = 1, 4 are struck by gear 5" (L291-293).
17. The eleven distinct window stretches carried by the 295 rungs (L324-326).
18. Maximal blocked run: "columns s .. s+L-1 with s-1 and s+L openings" (L261-262).

## Laws, each with its status

1. THE GEAR-5 LOCK: for a maximal blocked run of any machine containing gear 5, `c_5(s, L) = m_5(L)` (L261-264). Status: proved in writing by a five-case argument (L266-278); "Checked exhaustively for every L to 2000 (0 violations), gated at all 62 record stretches of m13..m31 and asserted column by column at EVERY maximal blocked stretch of every window at all 295 rungs (over 1.7 million stretches), no exception" (L280-282). Tree status: "FACT (forced, position only)" (L510). No kernel name is given.
2. Node 5e (the slot rule) as the same theorem: "Exact agreement in all five rows. Node 5e was a FACT measured at the eight full periods to m31 ...; it is now a theorem for every machine, every length and every maximal blocked stretch" (L291-305).
3. The exact residual: "the number of columns of the stretch that gear 5 does NOT strike is L - m_5(L) = floor(3L/5), for every L, with no dependence on the machine or the position" (L307-310). Follows from 1.
4. Specific to gear 5: "the minimum share of flank-allowed phases that attain m_g is 1.000 at gear 5 and 0.333, 0.143, 0.111, 0.077, 0.067, 0.053, ... at gears 7, 11, 13, 17, 19, 23, ..., falling like 2/(g-2), and already below 1 at L = 1 for every gear above 5" (L284-287). Measured by brute force, gears 5..97, lengths to 600 (L188-189).
5. The record's allocation law: "every gear of a record is at its coverage maximum subject to keeping the columns only it strikes"; "holds at 340 of 348 gear-cells and at every cell of m13, m23, m29 and m31. The eight exceptions are gear 13 at four m17 records and gear 19 at four m19 records" (L246-252). Measured, 62 record stretches of m13..m31.
6. "sum c_g against sum m_g is 11/12, 22/22, 33/34, 46/48, 61/63, 85/88: the record uses within 3 of the machine's whole coverage capacity at every machine" (L227-229). Measured.
7. Gears 5, 7, 11 at maximum in every record of m19..m31 (L132, table L205-212). Measured (gear 5 is law 1).
8. `L <= sum_g c_g <= sum_g m_g` (L83), "the capacity count, which is on the project's dead list"; `sum m_g / L` = 1.200, 1.294, 1.417, 1.455, 1.500, 1.544 at m13..m31 (L137, L367). Measured.
9. Closed form for `m_g(L)`: "the maximum count of a periodic 2-point set in a window of L is attained at a window starting on a point, so m_g = max(c_g at phase u, c_g at phase g-u)"; "gated against brute force at every gear 5..199 and twelve lengths" (L178-180).
10. B1: "Min-strikers is 1 on the longest, second-longest and third-longest window stretch at all 295 rungs" (L375-376).
11. The hinge gear is non-increasing in `q` at a fixed stretch: "measured at all eleven distinct window stretches with no exception" (L445-448); derived from 5d.ii's nested-decreasing holder law, "a sole column can gain a striker, never lose one" (L444-445).
12. Classification shares: period record 272 of 348 at max (78.2 %), 68 forced (19.5 %), 8 free (2.3 %); window's longest stretch 8,400 (29.8 %), 2,004 (7.1 %), 17,750 (63.0 %) over 28,154 gear-cells, free deficit at 292 of 295 rungs (L350-351). Measured.
13. Gap spectrum: "no 41, 42 at m29 and no 56, 57 at m31" (L170-171); "the record is isolated by 3 at both of the largest full periods" (L486-488). Measured, full periods.
14. Record counts 12, 20, 20, 4, 2, 4 at m13..m31, `F = 11, 18, 25, 34, 43, 58` (L168). Reproduced.
15. Cited from elsewhere: node 7a's cycle identity `F_c(M) = floor((F(M)-2)/5)` (L311); "F_W is the largest twin gap in (q, q'^2) (7d's kernel identity)" (L150); L4 the sole-striker requirement (L428, L538-539).
16. Hinge measurements: 12 to 53 hinge columns per longest window stretch (median 38) (L381-382); `g_h/q` min 0.225, median 0.575, mean 0.553, max 0.967 (L384); central half holds the `g_h` hinge at 31.2 % of rungs (L389-390). Measured, 295 rungs.

## Regularities whose mechanism is open

1. The eight exceptions to the allocation law: "gear 13 at four m17 records and gear 19 at four m19 records - the only cells where a gear could have had both and the record does not use the extra strike" (L250-252). reason: open.
2. "the record uses within 3 of the machine's whole coverage capacity at every machine" (L228-229). Measured, mechanism: open.
3. The overlap sum `c_g - L` = 1, 5, 9, 13, 19, 28 at m13..m31 (L229, L434); mechanism: open.
4. The record gap is isolated by 3 at m29 and m31 (no 41, 42; no 56, 57), "a fact the scan produces in passing" (L171), "A ledger fact" (L486).
5. Hinge position: the largest hinge gear sits in the central half at 31.2 % of rungs "against 50 % for a uniform position"; "the median hinge gear is 11 in the central tenth of the stretch, 19 in the next band and 23 in the outer fifth"; "the effect is in WHICH gear holds the column, not in how many hold it" (L389-396). Measured, mechanism: open.
6. Window-side per-gear lifts: gear 17 at 0.949 against baseline 0.537; gear 19 at 0.105 against 0.324, "below its own baseline" (L359-363). Summarised as "There is no profile above gear 5."; the per-gear values are not explained.
7. "Restricted to gears with m_g >= 2 the mean ratio settles at 0.725, 0.734, 0.732 at the three largest rungs" (L340-341). mechanism: open.
8. The top gear is at its maximum "in EVERY record at m13 and at m17, in 80 % at m19 and in half of m31's" (L217). Folded into the allocation law; no separate reason.
9. `sum m_g / L` "rising at every rung" (L367). Measured.

## Construction arguments

1. The gear-5 lock (proof L266-278; mechanism L415-424): "A blocked stretch is bounded by two openings, and an opening is a non-tooth of every gear. Gear 5 has two teeth and three open residues, so "the column before is open" removes two of its five phases and "the column after is open" removes two more; what survives is always inside the set of phases that maximise gear 5's count over the stretch. Nothing the machine does can prevent it: the argument uses only 6u = 1 mod 5 and the definition of a maximal stretch." Complete as a position statement.
2. Why only gear 5 (L287-289): "gear 5 has only three open residues, so the two flank conditions remove enough of the five phases to pin the rest inside the argmax; no larger gear has that little room." Stopped there.
3. What the lock forces (L307-313): "every maximal blocked stretch of length L obliges the gears {7..q} to cover exactly floor(3L/5) columns, arranged in gear 5's fixed alternation of blocks of two and one."
4. The slot rule (L291-305): the start opening's residue mod 5 names the twin slot; the five cases give node 5e. Complete.
5. Arc arithmetic for `m_g` (L39-43): "m_g(L) = 1 for every gear with g/3 > L, m_g(L) = 2 while L is between the two arcs, and so on"; consequence at the window (L439-441): "every gear above 3L can strike at most once, so it is "at maximum" for free". Complete.
6. Capacity (L82-89, L368-371): "a coverage profile can only give L <= sum_g rho_g m_g, the capacity count with weights below one".
7. The rest of a record (L426-435): "Each gear takes its coverage maximum unless doing so would cost it a column that only it strikes; then it takes one or two strikes fewer."
8. The window (L437-441; L356-357): "it is not chosen: it is whatever stretch the primes leave"; "Everything above gear 5 is a property of extremality - and the window has no extremality, because it is not chosen." Stopped there.
9. Why no rule can tie length to the hinge gear (L443-454): "For a FIXED stretch, the set of gears owning a column alone can only shrink as the machine grows ... So g_h is non-increasing in q at fixed L ... Any rule of the form L <= f(g_h) with f increasing must therefore break". Complete; last line L452-454: "a column (p, g m) loses its hinge as soon as q reaches m".
10. The hinge as pseudo-twin (L94-97, L376-381): "a hinge column is (p, g^a m) with p and m prime and m > q".
11. Why `g_h` is not reliably large (L386-387): "g_h is a maximum over 12-53 hinge gears, so it inherits the size distribution of the largest prime factor rather than any structure". Stopped there.
---

## The owner's words

None attributed to the human. Quoted phrases with other sources:

## Open leads

1. The eight free-deficit cells at records (gear 13 at m17, gear 19 at m19) (L250-252). Named, not followed.
3. "the missing quantity is a LOWER bound on the overlap sum c_g - L (1, 5, 9, 13, 19, 28)" (L369-371). Stopped.
4. The gap-spectrum isolation (no 41, 42 at m29; no 56, 57 at m31) (L486-488). Recorded, not followed.
5. The hinge geometry (L482-485): large hinge gears pushed to the ends. Recorded, not followed.
6. "In the limit the surviving hinge gears are only those owning a column (p, g^a) - a prime power" (L452-453). Stated, not followed.
7. "Outside the project, "a maximal gap in a sieved set is phase-locked to the smallest modulus" has no located published form for a two-class sieve" (L543-545).
8. "Nothing committed." (L22); results untracked. No kernel statement of the lock is mentioned.
