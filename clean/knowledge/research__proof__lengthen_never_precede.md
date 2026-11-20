# research/proof/lengthen_never_precede.md

## Objects

- a1. Column and strike: "Column `k` is the pair `(6k-1, 6k+1)`. Gear `g` strikes `k` iff `k = +-u_g (mod
  g)`, `u_g = 6^{-1} mod g`" (L21-22).
- a2. Engine and period: "The ENGINE at rung `q` is the machine `M = {5..q}` (all primes from 5 to `q`);
  its period is `P(M) = prod_{g in M} g` columns, i.e. `q#/6`" (L22-24).
- a3. Opening: "a column no gear strikes; column 0 is open for every machine" (L24-25).
- a4. Blocked run: "a maximal interval of blocked columns; runs are read as `(x, L)` = (first column,
  number of columns)" (L25-26).
- a5. Record `F(M)`: "the longest gap between consecutive openings (wrap included), so the longest run has
  `F(M) - 1` columns" (L26-28).
- a6. `d_0(M)`, initial run, `d_1(M)`: "`d_0(M)` is the first opening after column 0, so the **initial
  run** is `(1, d_0 - 1)`; `d_1(M)` is the second opening" (L28-29).
- a7. Ladder step: "`M -> M + q'` with `q'` the next prime after `q`, and `q''` the prime after `q'`"
  (L29-30).
- a8. Window top, prefix, section: "`W(q) = (q'^2 - 1)/6` is the top column of the window of `M`; the
  **prefix** of `M` is `[1, W(q)]`; the **section** of `M + q'` is `(W(q), W(q')]`" (L30-31).
- a9. Home column: "`h(q') = (q' -+ 1)/6`, the column whose member is `q'` itself" (L31-32).
- a10. Square column: `W(q)`, "`6W(q) + 1 = q'^2`" (L80).
- a11. Frontier: "`R_min(L)` = the least start of a run of length `>= L`; it is determined by the Pareto
  staircase (the runs longer than every run starting earlier)" (L32-35).
- a12. The merge law (cited): "every gap of `M + q'` is an old gap of `M` or a union of consecutive old
  gaps, the new gear striking the openings between them" (L35-36).
- a13. Theorem (E) and Reduction (R) (cited, L38-41): "for `6k - 1 > q`, column `k` is blocked under
  `{5..q}` iff it is blocked under `{5..floor(sqrt(6k+1))}`"; "the openings of `{5..q}` in `[1, W(q)]` are
  the twin columns (both members prime) with `6k - 1 > q`, plus `W(q)` when `q'^2 - 2` is prime".
- a14. Form A, Form B, Form C of the statement, full-period and prefix versions (L51-70).
- a15. The constant: "`c(M) = min_{L >= d_0(M)} R_min^M(L)/L`" (L62); "`c_pre(q) = min x/L` over the
  non-initial runs of `[1, W(q)]` with `L >= d_0(q)`" (L291-292).
- a16. The straddling run: "the run of `M + q'` containing `W(q)`, whose start is the start of `M`'s top
  prefix run and whose length is set by the first opening of `M + q'` above `W(q)`" (L101-103).
- a17. Section length: "`S(q') := W(q') - W(q) = (q''^2 - q'^2)/6`" (L106).
- a18. Exception classes: "absorbed (start 1), straddle (the run contains `W(q)`), deep (start `> W(q)`),
  other (inside `[2, W(q)]` without containing `W(q)`; E6 says impossible)" (L225-227).
- a19. Merge order: "`J` is the merge order of that run (1 + the openings of `M` inside it)" (L227-228).
- a20. `N_1`, `N_2`: "`N_1 = {d_0(M)}` if `q' = 5 (mod 6)` and `q'' = q' + 2`, else empty; and `N_2 = {W}`
  if `q'^2 - 2` is prime, else empty" (L366-367).
- a21. The three kinds of run at rung `q'`: inherited, straddling, interior section (L419-428).
- a22. `H_c(q)`: "every non-initial maximal run `(x, L)` of `{5..q}` in `[1, W(q)]` (top run truncated at
  `W(q)`) with `L >= d_0(q)` satisfies `x >= cL`" (L453-454).
- a23. The straddling condition (L471-473), in the twin coordinate "`t_1 - t_0 >= q' + 6` implies
  `t_1 - t_0 <= (t_0 + 7)/4.625 + 6`" (L480).
- a24. V8's hidden hypothesis: "`d_0(y_m(Q)) <= klo_m(Q)`" (L166-168).

## Laws, each with its status

- b1. E6 (the one-step effective-machine theorem): "On the columns `[1, W]`, the set of columns blocked by
  `M + q'` and not by `M` is `N_1 u N_2` ... In particular the home column `h(q')` is a new strike iff it
  equals `d_0(M)`, and `|N_1 u N_2| <= 2`." (L364-368). Status: proved (proof L370-383); "E6 PROVED (with
  direct-sieve gate, 428 rungs)" (L563); "0 discrepancies in 428 rungs" (L273-274). Not in the kernel:
  "The formaliser's target from this branch is E6" (L594).
- b2. Status: "E7 PROVED (0 exceptions in 8,152 cells)" (L563-564). Not in the kernel (L595).
- b3. E8 (the induction step): "For `c <= 6.25` and `q' >= 118`: `H_c(q)` implies `H_c(q')` provided the
  straddling run `(x_s, L_s)` of `M + q'` satisfies `x_s >= c L_s` whenever `L_s >= d_0(q')`." (L456-458). Status: "E8 PROVED with its proviso" (L564).
- b4. E8-a: "an interior section run never sets a constant below 4.625 at any rung `q' >= 11`, proved, not
  measured" (L446-447);
- b5. The `d_0` ladder law: "`d_0(M + q') = d_1(M)` when `(q', q'')` is a twin pair and `= d_0(M)`
  otherwise: **0 exceptions in 2,260 rungs**" (L279-280). Measured to `q = 19,997`; follows from E6.
- b6. `h(q') <= d_0(M)` "at all 2,260 rungs with equality exactly at the 340 twin rungs. This is an
  identity, not a Bertrand comparison" (L281-284), with the argument given.
- b8. Full periods m5 to m43: "Form B 305 cells, 148 exceptions (8 absorbed, 6 straddle, 134 deep, **0
  other**); Form A 297 cells, 140 exceptions" (L244-245). Measured (full periods to m31; prefix `2^35`
  for m37, m41, m43, L222-223).
- b9. The floor: "**The floor is 4.625 at every rung `q >= 23`: 0 rungs below it**, attained at exactly
  the 24 rungs `q = 23 .. 131` ... and never again" (L317-319). Measured, rungs 23 to 19,997. Base of the
  induction: "`H_{4.625}(q)` holds at every rung `q = 23 .. 19,997` (0 exceptions ...)" (L464).
- b10. The staircase of constants: eleven twin gaps as minimisers (table L297-311); "`c_pre` decreases
  exactly twice in 2,260 rungs" (L313); "Of the 216 finite minimisers, 211 are inherited runs, 1 is a
  straddling run, 4 are section runs (at `q' = 23, 137, 149, 197`; none after 197)" (L315-317); `c_pre`
  "infinite from `q = 1427` on" (L293). Measured.
- b11. Full-period constant: "`c(M)` = 3.25 (m7, m11, m13, at `(13, 4)`), 6.778 (m17, at `(61, 9)`), then
  4.625 at `(111, 24)` for m19 through m43 (nine machines)" (L264-265). Measured.
- b12. The straddling run: "never the initial run (0 of 2,260 ...)"; start "is the start of the last
  prefix run of `M` at 2,251 of 2,260 rungs and `W(q)` itself at the other 9"; ratio "`>= 4.625` at every
  rung `q' >= 23` (minimum 6.727 at `q' = 31`...)" (L321-326). Measured. "at least as long as the initial
  run of `q'` ... at **24 rungs, the last `q' = 487`**" (L338-340).
- b13. Interior section bound: "`W(q)/S(q') ... < 4.625` exactly at `q' = 7, 11, 13, 17, 19, 23, 31, 37,
  47, 53, 113`"; "the maximum of `q''/q'` over `q' in [127, 20,011]` is 1.0719 at `q' = 139`" (L343-346). Measured.
- b14. E6's set over 2,260 rungs: "the twin column `d_0(M)` alone at 281 rungs, the square column `W(q)`
  alone at 392, both at 59, **neither at 1,528**" (L275-276).
- b15. V8's hidden hypothesis: "`d_0(y_m(Q)) <= klo_m(Q)` holds at **399,973 of 399,973 cells**, `Q =
  3..10^5`, `m = 1..4`" (L350). Measured.
- b16. 2, 3, 4), (7; 1, 2, 3, 4), (11; 4), (23; 3, 4) and **no rung `y >= 29`** for any `m <= 4`" (L353-354). Measured.
- b17. The straddling condition implies "a twin in `(q'^2, 1.216 q'^2 + q']`. Chained from one twin, that
  is infinitely many twins." (L489-493). By argument.
- b18. Implications between the forms: "B implies A; C is independent of both" (L216; argued L57-66).

## Regularities whose mechanism is open

- c1. The floor 4.625 is never undercut and `c_pre` never decreases at any rung `q' >= 23` to 19,997
  (L313-319). The document reduces its persistence to the straddling condition (E8) and gives no
  mechanism for that condition: "mechanism: open separates it from the count." (L586).
- c2. The straddling ratio grows through the bands: minimum 4.00, 49.65, 198.2, 1,434, 9,500, 65,802
  (table L328-335). Filed "measurement with no structural content" (L590).
- c3. The straddling run is at least as long as the initial run at 24 rungs, "the last `q' = 487`"
  (L338-340); at the other 2,236 rungs "the twin gap across `q'^2` is shorter than the initial run"
  (L340-341). mechanism: open for why none occurs after 487.
- c4. `c_pre` is infinite from rung 1427 ("the initial run is the longest", L293). Filed "root question in
  disguise ... `F_pre < d_0`, a share statement" (L591-593).
- c5. Deep exceptions on the period are merges of order 2 to 4 only: "`J = 2` at 28, `J = 3` at 12, `J = 4`
  at 2" (L245-246). Filed "measurement with no structural content" (L590-591).
- c6. Section-run minimisers occur at `q' = 23, 137, 149, 197` and "none after 197" (L316-317). No
  mechanism beyond the prime-gap bound for the floor.
- c8. The minimum straddling ratio 6.727 at `q' = 31` "is also the maximum top-run share `tau = 0.0833` of
  valve_existence.md table 2" (L324-326). Stated as a coincidence of two extremes at one rung; no
  remark on why rung 31.

## Construction arguments

- g1. E6 (L74-84, proof L370-383): "a column `k <= W(q)` newly struck by `q'` has `q' | 6k -+ 1 =: n` with
  `n <= q'^2`; if `n = q' m` with `1 < m < q'` then `m` is coprime to 6 and its least prime factor `r`
  satisfies `5 <= r <= m < q'`, so `r <= q` and `M` already strikes `k`. So `m = 1` (the home column
  `h(q')`) or `m = q'` (the square column `W(q)`...)". Complete. Its limit: "None of this reaches beyond
  `W(q)`." (L112).
- g2. Why the guessed second column is not new (L91-93): "the column `q' - u_{q'}` (the other residue in
  `[1, q')`) holds the member `5q'` and is struck by gear 5". Complete.
- g3. The home column is new only at a twin (L377-383): "`q' - 2 > q` is impossible for a prime `q' - 2`
  since `q` is the largest prime below `q'`; so `q' = 5 (mod 6)` and `q' + 2` prime". Complete.
- g4. E7 (L401-410): "by E6 the only column of `[1, W(q) - 1]` blocked under `M + q'` and not under `M` is
  `d_0(M)` (when new), which is adjacent to the initial run `[1, d_0 - 1]`, so a run containing it
  contains column 1; hence every column of `R` is blocked under `M`." Complete; its one exception: "the
  run through the square column, which keeps its start and grows into the section" (L415).
- g5. Beyond the prefix (L112-116): "Beyond it `q'` has genuine fresh strikes (members `q' p` with
  `p >= q'` ...), the merge law acts with real chains, and a merge of several short runs of `M` at a low
  position can produce a run of length `L` before `M`'s first run of that length." Confirmed by the
  period table (L244-246); stops there (Forms A, B, C false on the period).
- g6. No chain on the prefix (L430-433): "E6 says a new gear strikes at most two old openings there, so
  the 'chain' ... has length at most one at each of two places, and neither fuses two runs of length
  `>= d_0`". Complete.
- g7. "the frontier's low staircase is inherited because the prefix is the twin-column set, which a new
  gear cannot touch except at its own twin and its own square" (L436-437). Complete (E6, E7).
- g8. Interior section runs (L105-110, L441-447): "A run of `M + q'` lying entirely in `(W(q), W(q')]` has
  start `x > W(q)` and length `L <= S(q')`, hence `x/L > W(q)/S(q') = (q'^2 - 1)/(q''^2 - q'^2)`."
  Completed by an outside prime-gap bound: "holds for every prime `q' >= 118` (Rohrbach-Weis 1964, prior
  art ...)" (L442-444).
- g9. The `d_0` identity (L282-284): "`6 d_0 - 1` is a prime above `q`, so `q' <= 6 d_0 - 1` and `h(q') =
  (q' -+ 1)/6 <= d_0`, with equality iff `q' = 6 d_0 - 1`". Complete.
- g10. E8 (L460-462): inherited runs by E7 and the `d_0` ladder, interior runs by E8-a, "Straddling: the
  proviso." This is the exact line where the induction stops.
- g11. What remains (L120-127, L469-499): "By (R) that run is the twin gap across `q'^2`, and '`x_s >= c
  L_s` at every rung' says the twin gap across every prime square is at most `1/c` of its position, which
  implies a twin above every prime square, i.e. the root."
- g14. Form A's upper limit (L53-55): "for `L > F(M) - 1` the machine `M` has no run of that length and
  `R_min^M(L)` is undefined (the record grows), so no form of the statement can speak there."
- g16. Why 19 -> 23 has no exception (L261-263): "23 has no new column in `[1, 88]` (`(23, 25)` is not twin
  and `23^2 - 2 = 527 = 17 x 31`), and its deep merges all produce lengths 25..33 that m19 never had".
- g17. Why the constants stay (L516-520): "the runs `(13, 4)` and `(111, 24)` are inherited unchanged (E7)
  until `d_0` excludes them (rung 17 and rung 137 respectively), and nothing arriving later can go below
  4.625 except a straddling run, which is a twin gap at a prime square".
- g18. V8's hidden hypothesis (L503-506): "used silently where its proof passes from `x <= klo` to `6x - 1
  > y`"; "it is supplied by the induction it certifies (a twin in `(Q/2, Q]` is turn 1 at `Q/2`)".
- g19. The section-run decrease at 19 -> 23 (L313-315): the run `(111, 24)` "is interior to the section
  `(88, 140]` because the prime gap 19 -> 23 is large: `W(19)/S(23) = 88/52 = 1.69`".
---

## The owner's words

"Owner's predictions on the scorecard (from V9 and the brief)" (L172):

## Open leads

- f1. "The formaliser's target from this branch is E6 (a statement about divisibility of `6k -+ 1` by `q'`
  below `q'^2`, kernel-sized) and E7 as its corollary on maximal runs." (L594-595). No record here of the
  formalisation.
- f2. "V8 needs the extra hypothesis `d_0(y_m(Q)) <= klo_m(Q)` ... But the theorem must say it." (L503-506). No record here that V8's statement was amended.
- f5. m37, m41, m43 are scanned on `2^35` columns only ("2.8 %, 0.07 %, 0.0016 % of their periods",
  L223); "The `F - 1` values at m37..m43 are those seen inside `2^35` columns" (L246).
- f6. The square column `N_2` "is the column the 17->19 straddle and the 451 rider rungs run through"
  (L389-390): "rider rungs" is not defined or used elsewhere in this document.
- f7. As written, the count of full-period steps gated for E6 is "the 11 full-period steps" (L184), "11 of
  11 steps exact" (L247-248) and "the ten full-period steps" (L274).
- f8. E8 below 118: "For `q' < 118` the same holds with the interior section runs of the rung added to the
  proviso." (L457-458); those rungs are covered by the direct check of section 3(f), not by E8-a's bound.
