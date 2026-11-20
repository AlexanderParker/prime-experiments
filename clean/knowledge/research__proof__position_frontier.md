# research/proof/position_frontier.md

## Objects

- a1. Column (L19-20): "Column `k` is the pair `(6k-1, 6k+1)`".
- a2. Strike (L20): "gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`".
- a3. Machine and period (L20-21): "the machine is `M = {5..q}`, its period `P = prod g`".
- a4. Opening (L21): "an **opening** is a column no gear strikes".
- a5. `F(M)` and blocked run (L22-23): "`F(M)` is the longest gap between consecutive openings (max-gap convention, wrap included), so the longest **blocked run** has `F(M) - 1` columns".
- a6. Window at rung `q` (L23-24): "the columns `(q/6, W]`, `W = (q'^2-1)/6`, `q'` the next prime".
- a7. Prefix (L27-28): the column range "`[1, W]`".
- a8. `R_min^>=(L)` (L30): "the least `x` in `R` such that columns `x, x+1, ..., x+L-1` are all blocked."
- a9. `R_min^=(L)` (L31-32): "the least `x` in `R` such that `x .. x+L-1` are blocked and `x-1`, `x+L` are open (a **maximal** run of length exactly `L` starting at `x`)."
- a10. `R_max` (L36): "the corresponding largest start".
- a11. Effective machine (L38): "`E(N) = {5..y}` with `y` the largest prime `<= sqrt(N)`."
- a12. `d_0` (L63-64): "`d_0` the first opening past column 0 (`d_0 = 2, 3, 3, 5, 5, 5` at m7..m23)".
- a13. Initial run (L207): "The run starting at column 1 has length `d_0 - 1`".
- a14. Pareto points / staircase (L165-166): "The Pareto points (a run longer than every run starting earlier) determine `R_min^>=` completely."
- a15. `bound(L)` and `y_L` (L287-288): "`bound(L) := ceil((y_L^2 - 1)/6) - L + 1`, where `y_L` is the least prime with `F({5..y_L}) >= L + 1`."
- a16. Big gears (L48, L82): gears "above `sqrt(6(x+L)+1)`".
- a17. Exception set of the layer law (L249-251): "A column has no effective striker iff **both** members are prime, and it is blocked iff a member is a gear; so the exception set is the set of twin columns whose smaller member is `<= q`." Called "the twin gear pairs".
- a18. `S_excl` (L331, L339): "columns with no effective striker"; "by definition the number of openings `E` leaves inside the run".
- a19. Pieces, junctions, fusion (L268-273): the run `[1, 169]` at `q = 997` "is **28 pieces** of the effective machine `{5..31}` ... fused at 27 junctions, and the fusing gears are `[41,43], [59,61], ...` -- twin gear pairs, one per junction, in order."
- a20. Frontier constant `c` (L359): "`c = min_{L > init} R_min^>=(L)/L` on the full period".
- a21. `L_0` (L74, L204, L391): the least length from which the frontier law holds; "`L_0 = d_0` exactly" (L204).
- a22. `F_W` / `F_pre` / `F_win` (L76, L202, L212): the longest run of the prefix `[1, W]` / of the window; used without a separate definition line.
- a23. The counterfactual family (L356-357): "20 members per machine, teeth `+-d_g` with `d_g` uniform on `[1, (g-1)/2]`, seed 20260906; the real member `d_g = (g -+ 1)/6` computed in the same run as a control."
- a24. The mirror (L61): "`k -> -k (mod P)`".
- a25. Window statement in location form (L326, L387): "`d_0 <= W`, i.e. *the run starting at column 1 stops before `W`*"; "`R_min^>=(W) > 1`".
- a26. Spectrum-plus-depth bound `L + 1 <= F_{S+1}(E)` / `F_J` (L91, L339-341): used, not defined in this document.

## Laws, each with its status

- b1. (R) The prefix is the twin pairs (L126-131): "the openings of `{5..q}` in `[1, W]` are exactly the twin-prime columns with `6k-1 > q`, plus the column `W` when `q'^2 - 2` is prime." Status: "proved here in a line" (L124); gate "exactly at `q = 23, 59, 97, 211` (4 of 4)".
- b3. One-step exception set (L509-510), kernel `OneStepE.new_iff`: "At one step the exact exception set is the home column d_0(M) iff (q', q' + 2) is a twin pair, and the square column W iff q'^2 - 2 is prime".
- b4. Inherited runs (L510-511), kernel `maxRun_succ`: "every maximal run strictly inside [1, W] is inherited".
- b5. Mirror on the frontier (L193-194, L407-408): "`R_max^=(L) = P - R_min^=(L) - L + 1`", "**0 mismatches in 88 realised lengths**, m7..m23". Measured. (The pre-registered form at L61 is written without the `+ 1`.)
- b6. Frontier law on full periods (L161-163, L409-410): "`R_min^>=(L) = 1` for `L < d_0` and `R_min^>=(L) >= 3.25 L` for `L >= d_0`: **0 exceptions in 113 (machine, L) cells**, m7..m29 full periods; minimum 3.25 at `(x, L) = (13, 4)`." Measured.
- b7. Frontier law in the prefix (L201-205, L411-412): "The same law in the prefix `[1, W]` with constant 3: **0 exceptions in 8,375 (rung, L) cells** over the 211 rungs of `q = 23..19,997` where `[d_0, F_pre]` is non-empty; minimum 4.625." Measured.
- b8. Exception set = twin gear pairs (L249-266, L413-415): "the exception set below `(q+1)/6` is exactly the twin gear pairs -- **7 of 7 exact count matches** at `q = 23..997`, every exception column below `(q+1)/6`." Measured; stated form (L264-266): "a gear's exclusive strikes open at `g^2` **except at its own column**, `(g -+ 1)/6`, and that column is exclusive precisely when `g` and `g +- 2` are both prime."
- b9. One brick above column 1 (L239-247, L416-417): "**0 columns with no effective striker** at 23 frontier-attaining stretches with `x > 1`, and the effective machine leaves each of them in exactly **one piece**." Measured.
- b10. Initial run longest (L221-225, L418-419): "The longest blocked run of `[1, W]` is the initial run at **2,038 of 2,038 rungs** from `q = 1427` to `q = 19,997`." Measured. "The last rung whose longest prefix run is not the initial one is **q = 1423**" (L221).
- b11. Initial run length (L207-209, L420): "`(d_0 - 1)/(q/6)` in `[0.973, 1.352]`, median 1.005, over **2,254 rungs**." Measured.
- b13. Frontier theorem (L283-296): "By (E) the whole stretch is blocked by `E = {5..y}`, so `L + 1 <= F(E)`, hence **R_min(L) >= bound(L)**"; "if `F(y) <= y^2/(6(c+1))` for every prime `y < q`, then `x >= c L + c + 1 + 5/6` for every blocked stretch of `{5..q}` starting above column `(q+1)/6`." Status: follows from (E) plus the ladder; "For any machine `{5..q}` whatsoever and any stretch whose top member is below `59^2 = 3481`, the frontier `x >= 1.25 L` is therefore **unconditional**." (L295-296)
- b14. Proved constants (L308-309): "the certified ladder proves the frontier with **c = 1.25** for all `L`, and **c = 1.54** once `L >= 6`."
- b15. Column 0 (L24-25): "Column 0 is open for every machine (`6*0+-1 = +-1` is divisible by no gear), so every run starts at column `>= 1`."
- b16. `F` ladder gate (L147): "(5, 7, 11, 18, 25, 34, 43)" reproduced exactly.
- b17. Persistent staircase (L179-183): "Columns 13, 53, 59, 111 carry the whole low frontier of every machine from m11 on ... (`R_min^>=(24) = 111` at m19, m23 **and** m29)." Measured (table L169-177).
- b18. Tight instance (L183-185): "the run at column 13 (columns 13..16, members 77..97), which is blocked by `{5, 7}` alone: `L = 4 = F({5,7}) - 1`, so the effective-machine bound is **exactly tight** there."
- b19. Fusion at column 1 (L268-273): `q = 997`: 28 pieces, 27 junctions, each a twin gear pair; `q = 211`: "11 pieces, 10 junctions, all twin gear pairs"; `q = 23`: "2 pieces fused by `[11,13]`". Measured at 3 rungs.
- b20. Position of the window's longest stretch (L227-230): "`x/W` has median **0.755**, is above 0.5 at 86.3 % and above 0.75 at 51.1 % of rungs." Measured, 2,254 rungs.
- b21. Family (L359-383): real `c` "2.8 to 5.1 times the family median and sits at the 85th-90th percentile of its own family at all three machines"; "0 of 60 counterfactual members has the initial run as its longest prefix run". Measured, 20 members at m13, m17, m19 and rungs 211, 401, 997.
- b22. Non-monotone `R_min^=` (L194-195): "0, 2, 3, 5, 9, 10 inversions at m7..m23".
- b23. Record ratio values (L298-299): "`F(y)/(y^2/6) = 0.480, 0.612, 0.348, 0.391, 0.374, 0.416, 0.386, 0.307, 0.362` at `y = 5..31`."
- b24. Layer / shadow law (L39-40, L446), cited `docs/proofs/15`, `15e`: "exclusive strikes of a gear `g` open at `g^2`"; "The shadow law (docs/proofs/15e) is the `m >= q^2` half; the `m = q` half is what the initial run is made of."

## Regularities whose mechanism is open

- c1. The measured constant against the proved one (L161-163, L308-313): 3.25 on periods (113 cells, 0 exceptions) and 4.625 minimum in the prefix (8,375 cells, 0 exceptions with constant 3), against a proved 1.25. "The brief's guess `c ~ 3` is right about the truth (measured 3.25) and wrong about what the record law buys (1.25)." mechanism: open for the measured value beyond the tight instance at column 13.
- c2. The persistent staircase (L179-181): "Columns 13, 53, 59, 111 carry the whole low frontier of every machine from m11 on; adding a gear lengthens the run already sitting there rather than creating an earlier one". mechanism: open.
- c3. Bimodality (L162-163): "There is nothing in between -- the ratio jumps from `1/(d_0-1)` to at least 3.25 in one step."
- c4. Slack values (L313): "measured / bound at the minimising `L`: 2.60, 2.60, 2.60, 3.60, 3.00, 3.00, 3.00 at m7..m29."
- c5. `(d_0-1)/(q/6)` in `[0.973, 1.352]`, median 1.005, 2,254 rungs (L207-209). The document describes what the run is made of (fusion by twin gear pairs, L268-273; "every gear is a member of the very column set it sieves", L382-383); no derivation of the range.
- c6. Position of the window's longest stretch (L227-229): median `x/W = 0.755`, above 0.5 at 86.3 % of rungs. mechanism: open.
- c7. The crossing (L209-225): "The window's longest stretch grows like `(log q)^2`. They cross, and the crossing is permanent" -- 2,038 of 2,038 rungs from `q = 1427`. The `(log q)^2` growth is stated, not derived.
- c8. Real `c` at the 85th-90th percentile of its own family at all three machines (L367-369). mechanism: open.
- c9. Growth above the knee (L187-190): "growth ratios 4.2, 1.1, 2.1, 1.0, 3.7, 1.7, 2.2, 2.3".
- c10. The same stretch is the tight instance across machines and rungs (L181-183): the run at column 111, "the twin gap `661 -> 809`", "is the tight instance of the frontier at m19, m23, m29 and (section 2) at every rung `q = 23..131`."

## Construction arguments

- g1. The spawning observation (L6-9): "if the effective machine at column k is only {5..sqrt(6k+1)}, then a blocked stretch of length L cannot begin before the effective machine is big enough to have a record of length L, and the record law F(y) ~ y^2/24 turns that into a linear frontier x >= 3L."
- g2. The pre-registered theory (L47-55): "A blocked stretch of length `L` beginning at column `x` is a blocked stretch of the effective machine `E(6(x+L)+1)` plus the strikes of gears above `sqrt(6(x+L)+1)`, and those strikes are never exclusive (layer law). So `L + 1 <= F(E)` ... If a frontier `R_min(L) >= c L` with `c > 0` held for **every** `L` and **every** machine, a stretch of length `W` could not begin at column 0 and the window statement would follow in location form."
- g3. Column 0 (L24-25): "Column 0 is open for every machine (`6*0+-1 = +-1` is divisible by no gear), so every run starts at column `>= 1`."
- g5. (R) (L126-130): "a composite below `q'^2` has least prime factor `<= q` unless it is `q'^2` itself. So the openings of `{5..q}` in `[1, W]` are exactly the twin-prime columns with `6k-1 > q`, plus the column `W` when `q'^2 - 2` is prime."
- g6. Proof of (E) (L135-138): "let `n = 6k+-1` have a prime factor `p` in `[5, q]`. If `p <= sqrt(n)` we are done. Otherwise `m = n/p < sqrt(n)`; `m > 1` because `n > q >= p`; `m` is coprime to 6, so its least prime factor `r` satisfies `5 <= r <= m < sqrt(n) < q'`, hence `r <= q`". Stopped by the kernel correction at L503-507: false outside the prefix, instance `q = 5, k = 8`; true with `6k + 1 < q'^2`.
- g7. The mirror (L61-62): "The mirror `k -> -k (mod P)` maps the maximal-run list to itself, so `R_max^=(L) = P - R_min^=(L) - L` exactly".
- g8. The induction on the machine (L283-296): "This is an **induction on the machine**, not a circularity: it uses `F` only at machines strictly below `sqrt(6(x+L))`".
- g9. Where the bound has content (L318-323): "`y = q` when `6x = q^2`, so the effective machine is a proper sub-machine only for `x < (q^2-1)/6`: the whole prefix except the new section `(q^2, q'^2]`. At the top of the window the bound reads `L + 1 <= F(M)`, the root itself".
- g11. The real-teeth identity (L380-383): "A random re-toothing has no notion of "gear `g` divides the member `g`", and it does not block column 1. The real machine's initial run is not a phase accident; it is the arithmetic identity that every gear is a member of the very column set it sieves."
- g12. Own-column exception (L264-266): "a gear's exclusive strikes open at `g^2` **except at its own column**, `(g -+ 1)/6`, and that column is exclusive precisely when `g` and `g +- 2` are both prime. Every such column lies below `(q+1)/6`."
- g13. Two regimes (L275-277): "above column `(q+1)/6` a frontier stretch is one effective-machine brick; at column 1 it is a chain of effective-machine bricks mortared by the machine's own twin gears."
- g15. Kernel one-step statement (L509-511): "At one step the exact exception set is the home column d_0(M) iff (q', q' + 2) is a twin pair, and the square column W iff q'^2 - 2 is prime (`OneStepE.new_iff`), and every maximal run strictly inside [1, W] is inherited (`maxRun_succ`)."
---

## The owner's words

No words in this document are attributed to the owner / the human. Words attributed to "the brief":

## Open leads

- f1. (L399-403) "What a proof would need instead: a bound on the length of the run at `x = 1` in terms of the gear set, i.e. on how far `pi_2(q)` twin gear pairs can chain the effective machine's pieces. ... Any non-circular version must forbid a *configuration* of twin gear pairs, not count them". Not picked up in this document.
- f2. The gap between `c = 1.25` proved and 3.25 measured (L308-313, L471-472, L481-482: "every stretch there obeys `x >= 1.25 L` provably and `x >= 3.25 L` measurably"). Not closed.
- f3. Reach of the unconditional form (L293-296): "which the ladder certifies to `y = 59` and the closure instrument to 41"; unconditional only for stretches "whose top member is below `59^2 = 3481`".
- f4. (L15) "Nothing is committed."; results gitignored (L11-13).
- f5. The persistent staircase columns 13, 53, 59, 111 (L179-181): observed, nothing later.
- f6. Mechanism check ranges (L240-241, L254-262): stretches factorised at 23 stretches and the exception-set table at 7 rungs `q = 23..997` only; the fusion anatomy at `q = 23, 211, 997` only (L268-273).
- f7. Family ranges (L361-377): m13, m17, m19 and rungs 211, 401, 997 only.
- f8. (L482-484) "concentrates the root on a single run, the one at column 1, whose length is `d_0`. That is node 1e.i's quantity" -- handed to node 1e.i; not worked here.
