# research/proof/top_machine_7.md

## Objects

1. **The wheels** (lines 11-13, 364-366): "the top machine `G` as a wheel of pairwise coprime odd gears acting on the pair coordinate"; "`G` is a finite set of pairwise coprime odd integers `g >= 3` (gears), acting on the pair coordinate by striking `n` when `n = 0` or `n = -2` mod `g`; `m = |G|`, `W = prod G`, `q' = min G`".
2. **`F_top(G)`** (lines 12-13, 366): "the longest run of consecutive struck pairs per period".
3. **Gap census `N_d(G)`** (line 13) and "the covering problem of L16 that both reduce to".
4. **Free / loaded wheels** (lines 13-15): "Free wheels = every gear above `2m`; loaded wheels = small gears present".
5. **Core / tail** (lines 14-15, 29, 367): "core gears = those at most `F + 1`; tail gears = the rest"; "`core(L) = {g in G : g <= L + 1}` and `t(L) = #{g in G : g > L + 1}`".
6. **Core phase vector** (lines 29-31): "assigns each core gear a residue and leaves the uncovered set `U = [0, L) \ (union of the core gears' traces)`".
7. **Domino cost `D(U)`** (lines 31-32, 394-395): "the sum, over the maximal step-2 runs of `U` inside each of the two parity classes, of `ceil(run/2)`".
8. **Trace of a gear** (lines 370-371): "a residue `a = (-x) mod g`; the gear's **trace** in `[0, L)` is `{c in [0, L) : c = a or a - 2 mod g}`".
9. **Pieces** (lines 40-41, 211-216): "a distance-2 domino or a single cell"; the **end pair** `{0, L-1}` (at `g = L + 1`) and the **wrap pair** `{0, L-2}` or `{1, L-1}` (at `g = L`); together "the ends-joining pieces" (lines 218, 693-694).
10. **Empty-core cost `D(L)`** (lines 64-67): "`D(L) = ceil(ceil(L/2)/2) + ceil(floor(L/2)/2) = 2 floor(L/4) + min(L mod 4, 2)`".
11. **`Lcap(G)`** (lines 304, 450): "`max { L : L <= 2 t(L) + sum over core of 2 ceil(L/g) }`".
12. **Universal regime** (lines 89, 484-485): "`g > d + 2` for every gear".
13. **`A(S)`, `e(S)`, `c_e(d)`, `M_k(d)`** (lines 89-92, 485-487): "`A(S) = {0, 2, d, d + 2} union {j, j + 2 : j in S}`", "`e(S) = |A(S)|`", "`c_e(d) = sum over S with e(S) = e of (-1)^{|S|}`", "`M_k(d) = sum_e c_e(d) e^k`".
14. **Pieces `J_p` and `r(d)`** (lines 95-97, 489-492): "`r(d)` = the least number of pieces `J_p = {p-2, p} n [1, d-1]`, `p in [1, d+1]`, `p != 2`, `p != d`, whose union is `[1, d-1]`", "`r(d) = infinity` when no such family exists".
15. **`B`, `u_p`, `f`** (lines 494-498): "`B = {0, 2, d, d+2}`", "`u_p(x) = 1 - prod_{j in J_p} (1 - x_j)`, the indicator that `p` is covered by one of the chosen dominoes", "`f(x) = 4 + sum over p not in B of u_p(x)`".
16. **Lean-shape definitions** (lines 546-560): `Offs`, `E` ("`E_g(S)`, the forbidden residues of n modulo g"), `ConsecOpen`, `Ncount`.
17. **K1, K2, K3** (lines 562-595): local characterisation; inclusion-exclusion over the interior positions with event "`A i` = position `n + i` is *not* struck"; CRT product per subset.

## Laws, each with its status

1. **L67 (W86) piece law** (lines 369-391): trace of `g > L + 1` is "always a subset of a distance-2 domino, and always inside one parity class"; `g = L + 1` may show the end pair; `g = L` a wrap pair; `g <= L - 1` a `g`-periodic trace. Status: proof block lines 379-386 ("QED"). Reading (line 388): "**A gear can join the two ends of the window if and only if `g <= L + 1`.**"
2. **L68 (W87) matching lemma** (lines 393-408): "`U` is contained in the union of `k` pieces, each a distance-2 pair or a single cell, **iff** `k >= D(U)`." Status: proof block lines 398-405; evidence "32,766 sets, **0 mismatches**" (`L = 1..14`).
3. **L69 (W88) loaded record rule** (lines 410-446): "`[0, L)` is coverable <=> min over core phase vectors of `D(U)` <= `t(L)`"; "`F_top(G) = max { L : min over core phase vectors of D_L(U) <= t(L) }`". Status: proved, necessity lines 421-425, sufficiency lines 427-435, monotonicity lines 437-440; evidence "**0 mismatches** against a full-period cyclic scan on **6,659** pairwise-coprime odd gear sets with period up to 24,000,000, of which **5,006 are loaded**; **0 of 13** ...; **0 of 8,855**" (lines 442-445).
4. **L70 (W89) capacity bound** (lines 448-458): "`F_top(G) <= Lcap(G)`". Status: proof block lines 452-453; evidence "37 gear sets, **0 violations**; equality at 10 of them, all with an empty core".
5. **L71 (W90) parity law, derived** (lines 460-467): "`max { L : D(L) <= m } = 2m - (m mod 2)`. Hence for a free wheel `F_top = 2m - (m mod 2)`". Status: derived as corollary of L69 (derivation lines 241-249); evidence "`m = 1..200`, **0 mismatches**; ... `L = 0..399`, **0 mismatches**".
6. **L72 (W91) sharp threshold, derived** (lines 469-482): "`q' >= 2m + 1` (`m` even), `q' >= 2m + 3` (`m` odd)". Status: derived (cases lines 473-478); evidence "8 values of `m`, three values of `q'` each, **0 mismatches**".
7. **L73 (W92) moment vanishing** (lines 484-510): "`M_k(d) = 0` for every `k` less than `r(d)`". Status: "PROVED", proof block lines 494-510; verified "exact over `d = 2..26`, up to 33,554,432 subsets per length, integer arithmetic, **0 failures**" (lines 314-315).
8. **L74 (W93) `r(d) = D(d - 1)`; `d = 4` degenerate** (lines 512-526). Status: argued in the statement from L68 ("singletons never reduce the count"); evidence "`d = 2..20`, **0 mismatches** (`d = 4` returning IMPOSSIBLE); the first non-vanishing `k` of `M_k(d)` equals `r(d)` at every `d = 2..26`, **0 exceptions**; `M_k(4) = 0` measured at `k = 0..8`".
9. **L75 (W94) degree law's converse** (lines 528-534): "`M_{r(d)}(d) != 0` at every `d = 2..26` except `d = 4`: **0 exceptions of 24**." Status: "measured"; "*Open*". "With L73 this makes `deg N_d = m - r(d)` exact".
10. **Free tiling iff parity law** (lines 291-299): "**the cover is a free tiling exactly when the parity law holds**". Status: derived in text ("L55's equivalence (b) = (c), derived").
11. **Wrong-boundary control** (lines 223-234): core `{g <= L}` against the scan: "**605**, every one exactly 1 short"; "sets where a break is even possible (`F + 1` is a gear) ... 1,422"; "At the other 817 the boundary gear is present at `L + 1` but the cover does not need it". Status: measured on 6,659 sets.
12. **Triple/quadruple tables reproduced** (lines 189-192): "`m = 3` gives `F = 5` at 1,330 sets and `6` at the 210 containing 7; `m = 4` gives `8` at 5,985 and `9` at the 1,330 containing 7". Status: computed from the rule, 0 of 8,855 mismatches.
13. **`r(d)` and `M_{r(d)}(d)` tables, `d = 2..26`** (lines 320-328). Status: exact computation; `r(d)` "computed three ways ... **0 mismatches**" (lines 316-318).
14. **Universal signatures** (lines 332-335): "`c_e(3) = c_e(5) = (1, -2, 1)` at `e = 4, 5, 6`"; "`c_e(6) = (1, -1, -3, 5, -2)` at `e = 4..8`". Status: computed, agree with published.
15. **K1, K2, K3 and assembled L22** (lines 562-602): "`N_d(G) = sum over S subset of [1, d-1] of (-1)^{|S|} prod over g in G of (g - |E_g(S)|)`". Status: proof sketches (lines 568-570, 580-583, 593-594); "Verified assembled: 5 wheels, `d = 1..10`, **0 mismatches**"; not in the kernel (ledger (d) item 3).
16. **Section 10 table "Holds without exception (the count)"** (lines 787-802): fourteen rows, each **0** exceptions (the wrong-boundary row: "605 of 6,659 ... **0** other sizes of failure"; capacity bound "**0** (exact at 10)").

## Regularities whose mechanism is open

1. Non-cancellation at `k = r(d)` (lines 528-534, 816-819): "`M_{r(d)}(d) != 0` at every `d = 2..26` except `d = 4`: **0 exceptions of 24**"; "no argument here rules out cancellation".
2. The values of `M_{r(d)}(d)` (lines 323, 328): -2, 2, 0, 2, -18, 96, 24, 24, -480, 6480, 1440, 720, -25200, 645120, 120960, 40320, -2177280, 90720000, 14515200, 3628800, -279417600, 17244057600, 2395008000, 479001600, -49816166400. Tabulated; no closed form is given (the document says only that the coefficient "is `r(d)!` times an alternating sum over the minimal covers", lines 532-533).
3. Which sets break under the wrong boundary (lines 229-237): 605 of the 1,422 sets where `F + 1` is a gear break; described as "the ones whose record cover genuinely needs the ends-joining piece", with examples (`{7,9,11}`, `{7,11,13}`, `{7,9,13}`); no criterion is given for the 605 against the other 817 beyond the `q' = F + 1` case.
4. Capacity-bound slack on loaded wheels (lines 305-310): "slack 6 at `{13..41}` (18 against 24), 9 at `{7,11,13,17}` (9 against 18), 123 at `{7..31}` (32 against 155)"; "progressively loose"; no rule for the slack.

## Construction arguments

1. What a gear can show (lines 379-386): "The two teeth are the residues `a` and `a - 2` mod `g`. Each residue class meets a window of length `L <= g` in at most one cell, so for `g >= L` the trace has at most two cells, at positions `c1 = c2 + 2` or `c1 = c2 + 2 - g`. The second case needs ... `g <= L + 1`; so for `g > L + 1` only the first occurs and the two cells differ by exactly 2." Reaches QED.
2. Pre-registered form of the same (lines 46-50): a gear `g > L + 1` shows a domino or one cell "*because* its two teeth are at distance 2 and `L - 1 < g - 2`".
3. Ends-joining pieces cross parity (lines 218-220, 389-391): "their separations are `L - 1` and `L - 2`, not 2, so at the corresponding parity of `L` they cross parity - the only pieces in the whole machine that can. Counting `g = L + 1` as a tail gear therefore breaks the rule."
4. Matching lemma (lines 398-405): "A piece meets `U` in at most two cells and those two are at distance 2, hence in the same parity class ... That graph is a disjoint union of paths ... a path on `j` vertices has maximum matching `floor(j/2)`". Reaches QED.
5. Necessity of L69 (lines 421-425): "the tail gears must cover `U`. By L67 each tail gear's trace is contained in a distance-2 domino, so by L68 covering `U` needs at least `D(U)` of them".
6. Sufficiency of L69 (lines 427-435): "Since `g > L + 1` and `0 <= c < L`, the residues `c` and `c + 2` are their own representatives modulo `g` ... The gears are pairwise coprime, so CRT produces a single `x` realising every chosen phase simultaneously". Reaches QED.
7. Monotonicity (lines 437-440): "restricting a cover of `[0, L)` to `[0, L')` for `L' < L` leaves the same phases covering every cell - so the coverable lengths are an initial segment".
8. Capacity bound (lines 452-453): "A cover of `[0, L)` covers `L` cells; by L67 a tail gear's trace has at most 2 cells and a core gear's at most `2 ceil(L/g)`." Reaches QED; stops as a bound: "progressively loose on loaded wheels with small gears" (line 307); refinement left as ledger (d) item 4.
9. Parity law (lines 241-249): empty core, "its two parity classes are single step-2 runs of `ceil(L/2)` and `floor(L/2)` cells"; "The defect `-(m mod 2)` is the one cell with no partner inside its own parity class."
11. Threshold, odd `m` (lines 285-289): "what remains is two runs of `m - 1` cells **each** - and `m - 1` is even, so each tiles exactly ... That single parity bit - whether `m - 1` is even - is the whole of the `+2`."
12. Free tiling iff parity law (lines 292-297): "(since `D` is non-decreasing) iff `F <= 2m - (m mod 2)`; and `F >= 2m - (m mod 2)` always (attainment, which needs no hypothesis at all)".
13. When a break is possible (lines 229-231): "A break *requires* `F + 1` to be a gear, because at length `L` the only gear whose classification changes is `g = L + 1`". Exact stop: "the record actually drops at **605** of those 1,422 - the ones whose record cover genuinely needs the ends-joining piece" (no criterion follows).
14. Why the three named sets do not break (lines 234-237, 772): "at `q' = F + 1` ... the record is already a free tiling".
15. Why 7 splits the triple/quadruple tables (lines 191-192): "because 7 is the only gear among 7..97 that is at most `L + 1` at those record lengths".
16. Moment vanishing (lines 502-510): "a monomial of the multilinear form of a function that does not depend on some variable `x_j` cannot be the full monomial ... if fewer than `r(d)` pieces are available in any term - which is the case whenever `k < r(d)` ... no term depends on all `d - 1` variables". Reaches QED. Exact stop: lines 532-534, "*Open:* the top coefficient at `k = r(d)` is `r(d)!` times an alternating sum over the minimal covers, and no argument here rules out cancellation"; again lines 816-818.
17. `r(d) = D(d-1)` and `d = 4` (lines 513-519, 337-343): "By L68 singletons never reduce the count ... The two excluded pieces `J_2` and `J_d` are also singletons ... **except at `d = 4`**, where they are the only pieces containing position 2 at all; there the covering is impossible".
18. Additive form (lines 809-810): "a core gear inside a longer window contributes `2 ceil(L/g)` cells, and the additive form prices it at 2."
19. Cost of the minimisation (lines 658-659): "the run structure of `U` is local, so the cost is a sum of local terms and the obstruction is only the phases' global periodicity." Exact stop: line 813, "no polynomial route was found in this branch".
20. No primality used (lines 170-171, 358): "nothing in this branch uses primality, only pairwise coprimality and oddness"; "The composite gear 9 behaves like any other gear at every stage".
21. K1 / K2 / K3 (lines 568-570, 580-583, 593-594): "Proof in one step from the definitions ... No arithmetic beyond `mod` rewriting"; "no property of the machine enters"; "exactly the existing `wheel_count` argument with the per-gear allowed set `Finset.range g \ E d S g`". Stop: not yet in the kernel (line 666).
22. Zone record bound restated (line 644): "by L59 the zone's open pairs are `P' - P = 2` in primes above `Q`; an upper bound on the record is a lower bound for a linear twin-prime problem." Stop: "**This is the range, not the wheels**".
---

## Open leads

1. Ledger (d) item 1 (lines 653-659): "is there an algorithm polynomial in `L` and `|core|` (or a closed form) for `min over core phase vectors of D_L(U)`?" Attack named (transfer matrix / DP). "This is the natural child branch." (Not picked up within this document; `top_machine_8.md` is that child branch, see section 3 of this report.)
2. Ledger (d) item 2 (lines 660-665): "`M_{r(d)}(d) != 0` (L75). Measured 0 exceptions to `d = 26`, open." Attack named: "the sum is a product of two one-dimensional sums; evaluate them." "This is the one arithmetic step between L73 and a full proof of L25" (lines 533-534).
3. Ledger (d) item 3 (lines 666-668): "L22 in the kernel. The shape is now written ... only K2's general `Finset.powerset` inclusion-exclusion is new machinery."
4. Ledger (d) item 4 (lines 669-674): "A per-gear parity-refined bound ... ask whether the refined `Lcap` equals `F_top` ... whether it is ever tight on a loaded wheel."
5. Lines 602-604: "Carrying L22 into the kernel carries L4, L9, L15, L18 and (with L73 and L74 ...) L25 and L26 with it." Stated as a consequence, not done here.
6. L18 "closed modulo L75" (line 623): rests on the open item 2.
7. `r(d)` by independent exact set cover only "to `d = 20`" (lines 316-317, 521) while the moments run to `d = 26`.
8. Line 634: "a specific wheel with small gears still needs the full sum" (census beyond `d = 20`).
9. Line 773: gear sets with period between `2.4 x 10^7` and the pre-registered `2 x 10^8` were not scanned.
10. Line 3 / register: "Future documents number from W103."
