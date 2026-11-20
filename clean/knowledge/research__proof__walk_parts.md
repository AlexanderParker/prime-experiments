# research/proof/walk_parts.md

## Objects

1. Home: "Home (-1, 1): open to every gear" (L11).
2. Gear pair: "A gear pair (g, g+2), both prime: open to every prime gear other than its two members" (L12).
3. A twin in a window: "(t, t+2) in a window: open to every gear up to q" (L14).
4. Axis: "a multiple k M of the product M of a gear set S containing 2 and 3; the pattern of S is symmetric about every such multiple" (L19-20).
5. Step (flip): "A step from the column n about the axis a lands on flip a n = 2a - n - 2, the left member of the mirror image" (L20-21).
6. Slide: "Two steps compose to a slide: flip a (flip b n) = n + 2(a - b)" (L23).
7. Carried gear: "a gear dividing the axis product 2a" (L27).
8. The landing law: "h strikes the landing of the step about a from n iff 2a = n + 2 (mod h) ... or 2a = n (mod h)" (L29-31).
9. A walk and its alternating sum: "A walk about a_1, a_2, ... ends at 2A - n - 2 (odd length) or n + 2A (even), A the alternating sum" (L41-42).
10. The target zone: "A landing (12m - 1, 12m + 1) with 12m + 1 < P^2, the gear set holding every prime of [5, P), and every gear not dividing 12m missing both members" (L49-50).
11. The carry cap: "the distinct primes a walk carries all divide A, so their product is at most A" (L52-53).
12. The joint step: "one axis k M inside the window that settles every remaining gear at once" (L62-63).
13. The origin lever: "a landing L is open to h if some column v open to h has h dividing L + v + 2; L is then the flip of v about the axis (L + v + 2)/2, which h divides" (L90-91).
14. The stride: "moving the axis by j D units moves the landing by 2 j D M" (L115); "a stride equal to the product of the gears already settled" (L122-123).
15. The greedy settle walk (unrestricted sequential walk): "start at the zone start k_0; for each gear h = 5, 7, 11, ... in turn, if the current landing is struck by h move by the stride D (the product of the gears already settled), trying j = 0, 1, 2; then D := D h" (L145-147).
16. THE REPAIR WALK: "Origin: the zone start. Rule, the same at every step: take the smallest gear striking the current column and move forward by the smallest amount that clears it. Stop when no gear strikes." (L185-187).
17. L(q): "the painted run at the zone start" (L206-207).
18. The gear-selection rule space: "origins home, the gear pairs (5, 7) .. (101, 103), the largest pair below q; extra gears none, {q}, {p-}, ...; multiples 1 .. 12, q, p-, the first above q. 700 rules on the 426 machines 11 .. 3000, plus 288 q-dependent rules" (L218-221).
19. The owner's spiral: "Phase 1, the spiral: from home (-1, 1), one flip per gear, k = 1, the mirror set {2, g} for g = q, then the next lower gear, down to 3, directions alternating up, down, up, ..."; "E(q) = -1 + 4 (q - p' + p'' - p''' + ... +- 3)"; "Phase 2: one more flip of 2 or 3 (up or down) lands on a twin" (L242-249).

## Laws, each with its status

1. "Home (-1, 1): open to every gear. PROVED [MirrorWalk.home_open]" (L11).
2. Gear pair open to every other prime gear: "PROVED [MirrorWalk.pair_open]" (L12-13).
3. The flip: "PROVED (definition) [MirrorWalk.flip]" (L21-22).
4. Two steps slide: "PROVED [MirrorWalk.flip_flip]" (L23).
5. Carried gears: "PROVED [MirrorWalk.flip_carries, openTo_flip_iff]" (L27-28).
6. The landing law: "PROVED [MirrorWalk.struck_flip_iff]" (L29-32).
7. One class per side: "for a prime h not dividing 2M, two axes k M, k' M whose landings are both struck on the same side by h have k = k' (mod h). PROVED [MirrorWalk.same_class_of_struck]" (L33-34).
8. One gear never blocks a step: "among any three consecutive multiples k0 M, (k0+1) M, (k0+2) M some axis lands the origin on a column open to h. PROVED [MirrorWalk.exists_axis_open]" (L35-37).
9. Walk end: "the end is open to exactly the gears dividing 2A that the origin was open to. PROVED [MirrorWalk.walk_eq, openTo_walk_iff]" (L41-43).
10. From home: "every walk lands on (2A - 1, 2A + 1), open to every gear dividing A. PROVED [MirrorWalk.walk_home_odd, walk_home_even, landing_open_of_dvd]" (L44-45).
11. Target zone: "is a twin prime pair. PROVED [MirrorWalk.landing_twin]" (L49-51).
12. Carry cap: "a landing inside the window (2A + 1 <= q^2) carries at most the primes whose product is at most q^2 / 2. PROVED [MirrorWalk.carried_product_le, carried_product_le_window]" (L52-54).
13. The joint step: "OPEN" (L82). "For two gears this follows from the two one-gear statements and the Chinese remainder theorem within h h' consecutive multiples" (L65-66).
14. "PROVED [anchor_certifies]" (L90).
15. Origin lever, measured (table L99-105): gears certified by some origin "3 of 9" (q = 31), "4 of 24" (101), "14 of 77" (401), "22 of 167" (1009), "40 of 429" (3001); largest certified 13, 23, 103, 317, 877.
16. "PROVED [openTo_add_of_dvd]"; "PROVED [flip_stride]"; "PROVED [exists_axis_open_stride]"; "PROVED [settle_two]: distinct primes h, h' >= 5 not dividing 2M: some axis k M with k_0 <= k <= k_0 + 2 + 2h lands the origin on a column open to both" (L114-121).
17. Sequential settling of r gears: "r gears are settled one after another within 2 (1 + h_1 + h_1 h_2 + ... + h_1 ... h_(r-1)) multiples of M" (L124-125). No kernel name is attached to the r-gear form. Cost table L128-134: gears settleable inside the zone 1, 2, 3, 5, 5 at q = 11, 31, 101, 401, 1009.
18. Unrestricted sequential walk, measured: "Machines 11 to 3000 (426): the final landing lies inside the window at 236, outside at 190. Moves per walk: mean 2.5, at most 9" (L151-152).
19. Sequential variants, measured: "none is consistent; the best is the baseline (236 of 426)" (L181-182).
20. The repair walk, measured: "Machines 11 to 20000: lands on a twin inside the window at 2258 of 2258. Steps: mean 6.4, maximum 41 (q = 13007). Largest move: 2 columns. Open columns passed over by a move: 0." (L189-190).
21. The repair walk's parts, "proved (kernel proofs/MirrorWalkRepair.lean, round 48)": "clear_step: a prime gear h >= 5 striking column k misses k + 1 or misses k + 2"; "a step never passes a column open to the machine"; "reach_first_open: ... reaches an open column at or below t"; "landing_twin: that column, if below q^2, is a twin prime pair" (L194-203).
22. L(q), measured: "mean 8.7, max 55 to 20000, against zones of millions" (L207). (The document also gives "Steps: mean 6.4, maximum 41" at L189; both figures are as written.)
23. Gear-selection search, measured: "No rule is perfect. The top scores (0.70: origin (11, 13), gears {5, 7}, k = 5) are artefacts" (L223); "The rules whose landing moves with q ... land on a twin at 44 to 54 of 426 machines. A random column near 12q is a twin at 0.068; these rules score 0.10 to 0.13" (L227-229).
24. The spiral, checked on machines 5 to 5000: "the endpoint E(q) sits between 1.4 q and 2.7 q (mean 2.01 q)" (L251); phase 2 "within 6 of E ... at 8 of 8 machines to 29, 7 of 15 to 100, 47 of 143 to 1000, 113 of 501 to 5000" (L253-254); "the distance to the nearest twin grows with q (mean 3.2, 7.7, 16.2, 22.6 ...; median 14 overall, largest 100 at q = 5000)" (L254-256).
25. Closing move against the status of q, machines 5 to 5000: "30 of 125 left-member machines, 41 of 125 right-member, 124 of 417 isolated (all near 30 percent)" (L262).

## Regularities whose mechanism is open

1. The repair walk "lands on a twin inside the window at 2258 of 2258" for machines 11 to 20000 (L189). The document: "its termination inside the window is exactly the one open statement" (L208-209).
2. The repair walk's length stays small: "Steps: mean 6.4, maximum 41" (L189); "L(q) (mean 8.7, max 55 to 20000, against zones of millions)" (L207). mechanism: open.
3. The spiral endpoint "sits between 1.4 q and 2.7 q (mean 2.01 q)" on machines 5 to 5000 (L251). The document says "by construction" (L252); the range itself is checked, not derived.
4. The spiral's closing flip works at "8 of 8 machines to 29" (L254). Reason given: "twins are dense near 2q there" (L257-258).
5. The closing move is "all near 30 percent" in every class of q (L262).
6. The unrestricted walk stays inside "at 236" of 426 (L151); "The same final k for whole runs of machines (293 to 353)" (L169). The second has a reason given (L169-170).
7. Gears repaired over all walks: "5: 4478, 7: 2526, 11: 1626, 13: 1333, 17: 740, 19: 623, 23: 463, 29: 364, 31: 287, 43: 234" (L191-192). No comment in the document on the list.

## Construction arguments

1. One gear never blocks a step: "(the three landings sit in three distinct classes mod h, and at most two classes are struck)" (L117-118); kernel exists_axis_open (L35-37). Complete for one gear.
2. Carried gears keep openness: "a gear dividing the axis product 2a finds the landing open iff it found the origin open" (L27-28). Complete.
3. The landing's fate per gear: "The landing's fate for each gear is one congruence between the axis product and a member of the origin" (L31-32). Complete per gear.
4. The carry cap: "the distinct primes a walk carries all divide A, so their product is at most A, and a landing inside the window (2A + 1 <= q^2) carries at most the primes whose product is at most q^2 / 2" (L52-54). Complete.
5. Carried or settled: "Every gear the landing must be open to is handled in one of two ways ...: carried ... or settled by the landing law ... The carry cap says the carried set is small; the one-gear theorem says each remaining gear is settled by the choice of k within three consecutive multiples."
6. Settling in sequence: "the stride must be a multiple of each settled gear so they stay settled, and coprime to the new one so its three landings are distinct classes" (L123-124).
7. The origin lever: "Every known twin, every gear pair and home is such a v for the gears it is open to ... the certified set is no longer the divisors of one axis sum but the union over origins, and the carry cap applies per origin, not to the union" (L91-95).
8. The unrestricted walk cannot return: "The landing there is unstruck by every gear up to q but far above q^2, so nothing says it is prime. It cannot come back: the column's class modulo the product is fixed, and the class's representative in the window is the one it did not land on." (L165-168).
9. The repair walk's step: "a prime gear h >= 5 striking column k misses k + 1 or misses k + 2 (its two teeth cover at most two of any three consecutive columns). So a step is always 1 or 2." (L196-197); "a step never passes a column open to the machine" (L198-199); "So the repair walk from the zone start
10. A one-flip rule: "A one-flip rule that always lands on a twin would have to carry every gear, and the carry cap forbids that inside the window" (L237-238).
12. The spiral lands in the window: "Each flip moves by 2 M = 4g, so the spiral ends at E(q) ..., the alternating sum of the odd gears, four times, from home" (L244-248); "phase 1 lands inside the window by construction at every machine, using every gear once, no test of anything" (L252-253).

## The owner's words

1. "Owner's direction: no counting. Stick to the mechanism of the walk: the origin pair, the rules for taking steps, the actual landing of each step, how each landing relates to its last step, and the target zone. Each part gets its own proof; the walk is open as one object." (L3-5).
2. "Both levers (owner, 2026-09-13): the origin lever and settling gears one after another" (L84).
3. "Owner: if the steps are not restricted to the window, does the sequential walk land on a pair inside the window?" (L144-145).
4. "Owner: do not rule the sequential walk out; look for a consistent origin type with a consistent per-step rule (step count may vary)." (L178-179).
5. "Owner: mirrors are transport; build the origin pair and the mirror's gear set from the machine's knowledge (twins live in the 6k class, the landing must fall in (q, q^2], q strikes only at q^2, the target is the first twin after q); look for one flip, with the right gears added to 2 and 3 (q, or the gear before q), that always lands on a twin in the window." (L214-217).
6. "The owner's spiral (found by hand on the flip explorer, machines 5 to 23; 2026-09-13)" (L240), described at L242-249.
7. "Closing move against the status of q (owner, 2026-09-13)" (L262).

## Open leads

1. The joint step: "What is not yet a theorem: one axis k M inside the window that settles every remaining gear at once" (L62-63); "the joint statement over all remaining gears within the window is the open part" (L66-67); "The joint step for all gears at once remains the open part, now with its per-gear cost proved" (L139-140).
2. The repair walk's termination: "What is left, as a property of this walk: that it stops before the window's end, i.e. that the first column above q open to every gear lies below q^2" (L205-206).
3. The origin lever with twins as origins: "a walk that hops through known twins certifies the final landing for the union of what each visited origin can carry ... the carry cap applies per origin, not to the union" (L92-95). The table tests only "the origins available without search (home and the gear pairs below q)" (L96-97).
4. The spiral: "at larger machines the closing step needs a scan of growing length" (L258). Nothing follows in this document.
5. The r-gear sequential settle bound (L124-125) is stated in prose after settle_two; no kernel name is given for it.
