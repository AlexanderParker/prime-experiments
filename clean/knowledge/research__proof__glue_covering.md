# research/proof/glue_covering.md

## Objects

1. Machine `M = {5..y}` "with gear set `G`, `u_g = 6^{-1} mod g`, teeth `T_g = {u_g, -u_g} mod g`; gear `g` strikes column `k` iff `k mod g in T_g`. Period `P = prod_{g in G} g`" (L26-27).
2. A 3-run: "four consecutive openings `x_0 < x_1 < x_2 < x_3` with `L = x_1 - x_0`, `v = x_2 - x_1`, `R = x_3 - x_2`. Its outer sum is `L + R`" (L28-29).
3. The glue target and hole: "`T = L + R - 1` target offsets `j = 0 .. T-1` and the hole `h = L - 1`" (L31).
4. A colouring and its bases: "`sigma : G -> {left, right}` ... the base `b_g = x_0 + 1` if `sigma(g) = left` and `b_g = x_0 + 1 + v` if `sigma(g) = right`. Offset `j` is covered iff `(b_g + j) mod g in T_g` for some `g`. The colouring glues iff every `j != h` is covered." (L31-34). Called "version B of 2g.i, restated as a covering condition" (L30).
5. The certificate point `z`: "By CRT there is `z` with `z = b_g (mod g)` for every gear; then column `z + j` is blocked in `M` exactly when offset `j` is covered" (L37-38).
6. Loss: "A certificate that instead exhibits an adjacent pair of total `L + R - c` proves `L + R <= F_2 + c`; `c` is its loss. `c = 0` is the target." (L41-42).
7. C2: "the two-colouring above (the glue)" (L44).
8. C2+f: "two colours plus `f` free gears, each given an arbitrary residue `t_g in Z_g` (search over all `g` values), subject to not covering the hole" (L45-47).
9. Cs, the shifted glue: "right base `x_0 + 1 + s` for `s != v`. `s = v + t` (`t >= 1`) overlaps the flanks by `t` and, when it succeeds, certifies `F(M) >= L + R - 1 - t`" (L48-50).
10. Cx, the cross glue: "the left flank of this run glued to the right flank of a DIFFERENT opening of `M` whose right gap is `R' >= R`; success certifies `F_2 >= L + R' >= L + R`" (L51-52).
11. The J-run construction: "For `J` consecutive gaps `g_1 .. g_J` the same construction with right base `x_0 + 1 + (x_{J-1} - x_1)` puts the hole at `h = g_1 - 1` again, so a glueing colouring certifies `F_2 >= g_1 + g_J`" (L53-56).
12. Theory T: "The glue is a covering statement that holds for every 3-run with `v >= 6`, up to a bounded loss." with the predicted obstruction "a gear that is the unique available coverer of a column on each side and therefore is asked for both phases at once" (L60-64).
13. "Attaining 3-runs with `v >= 6`": used throughout (L5, L70, L124); the term is taken from 2g.i and is not defined in this document.
14. Trivial run / HARD run: trivial `v >= min(L,R)`; hard `v < min(L,R)` (L138, L145 column heads, L155-157).
15. The constant colourings: "all gears left" (glues when `v >= R`), "all gears right" (glues when `v >= L`) (L138-140).
16. The two shadows: `h + v` ("under the left base this offset is the column `x_2`, an opening ... under the right base it is `x_2 + v`") and `h - v` ("under the right base it is `x_1`, an opening; under the left base it is `x_1 - v`"); "the target offsets that only ONE side can cover" (L186-192). Named "left shadow `x_1-v`" and "right shadow `x_2+v`" (L267).
17. The move: recolouring one gear from left to right; "the least number of gears re-phased away from the constant colouring" (L178-179, L216-217).
18. `d_g = 2u_g`; "the chain law's alphabet", `v = 0, +d_g` or `-d_g (mod g)`, "whose least positive representatives are the letters `a_g, b_g` of gear `g`" (L218-220).
19. `Leg(v) = {g : v = +-d_g mod g}` (L234); `Pad(v)`: gears with `v = 0 (mod g)`, "`v` padded at `g`" (L223, L244 column head).
20. Shadow-striker (a gear striking a shadow column) and "movable shadow gear" (L236 column head, L306 column head).
21. The 20 residual runs of 2g.i, listed one by one with `(L,v,R)` and `x_0` (L267-288).
22. The six deep residuals at m29 / m31 "chosen at the extremes" (L304-313).
23. The family: "200 random symmetric-tooth members (teeth at `+-v_g`, `v_g` uniform in `1..(g-1)/2`; the alignment-rules section 5 family), each on its full period" (L326-327).
24. The separation profile `N*(S) = max over openings p with p + S an opening of (leftgap(p) + rightgap(p+S))`, "so `N*(0) = F_2` and `N*(v) >= N(v)`" (L357-359; named "the separation profile" L489-490).
25. `N(v)` (2g.i's neighbour sum; used L56, L318, L438, L516), `F`, `F_2` (ladders at L117), `Q*_3^literal`, `Q*_4`, the letters `a`, `b = q' - a` and the chain budget `F + q' = F + a + b` (L438-443, L456).
26. The exact residual configuration: "A hard 3-run in which (i) the right shadow `x_2 + v` is struck only by gears for which `v` is neither `0` nor a letter, and (ii) every such gear holds a target column alone" (L430-432).
27. The STRENGTHENED pair statement `F_2 <= F + a` (L447-449).
28. The instrument: "the covering core: masks, the exact solver, the free-gear and shifted variants" (`gl_glue.py`, L105-106); unit propagation on the covering instance (L73-74, L569).

## Laws, each with its status

1. Part (i) of the glue lemma: "The hole is never covered: under the left base `h` is the column `x_1` and under the right base it is `x_2`, both openings." (L35-36). Status: part of the glue lemma, "the glue lemma is proved" (L4).
2. The certificate: a glueing colouring proves "`M` contains `L-1` blocked columns, an opening, `R-1` blocked columns, hence `F_2(M) >= L + R`" (L37-40).
3. Ladder reproduced: "`F = 11, 18, 25, 34, 43, 58` and `F_2 = 16, 25, 31, 39, 55, 68` at m13..m31" (L117-118).
4. G1 gate: C2 succeeds at 430 of 450 (95.6%) attaining 3-runs with `v >= 6` at m13..m23; failures 0 / 2 / 6 / 12 at `v = 6`; `v = 6` (4), `v = 7` (2); `v = 7` (6), `v = 8` (4), `v = 11` (2) (table L124-130). "2g.i reported 446/426 with the SAME 20 failures and the same per-`v` counts" (L132). Measured, full periods.
5. The peel bound `max(L,R) + v <= F_2` "(alignment-rules 736-790, Theorem D)": "Cited, not re-derived." (L141-143).
6. (P2) The trivial case: "If `v >= min(L, R)` then `L + R <= F_2`. This is the peel bound ..., and the constant colouring is its covering-language proof. It covers 756 of the 862 attaining 3-runs with `v >= 6` at m13..m31." (L412-414). E6: "Every trivial run (`v >= min(L, R)`) glues: 756 of 756 attaining runs at m13..m31, as the peel bound forces." (L519-520).
7. Hard attaining runs, C2: m17 2 of 4 (50.0%), m19 10 of 16 (62.5%), m23 8 of 20 (40.0%), m29 0 of 22 (0.0%), m31 10 of 44 (22.7%), total 30 of 106 (28.3%) (table L145-153). Measured, full periods. "Every one of the 20 residuals of 2g.i is hard." (L155-156).
8. Every 3-run with a large outer sum: C2 on hard runs with `L+R > F`: 4 of 6 (m17), 2 of 8 (m19), 0 of 6 (m23), 264 of 3420 (m29, `L+R >= 35`), 8 of 202 (m31, `L+R >= 58`); with `L+R > F-6`: 22 of 26, 46 of 76, 24 of 168 at m17, m19, m23 (table L162-172). Measured.
9. Moves used: "the count is `0` (trivial) at 756 of 786 successes and `1` at almost all the rest; `2` occurs twice at m17, `2` and `3` occur 74 times in m23's `L+R>=26` sweep and 16 times in m29's" (L178-181). Measured.
10. The shadow lemma (E1, P1): "In the glue instance of a 3-run the target offsets that only ONE side can cover are exactly two", `h + v` (in the target iff `v <= R - 1`) and `h - v` (in the target iff `v <= L - 1`). Status: "proved, and verified exhaustively"; "0 violations on 23,880 3-runs (188 at m13, 2754 at m17, 10,288 at m19, 10,650 at m23; every 3-run with `v >= 6` and `L + R > F - 12`)" (L186-202, L410-411, L506-508).
11. Consequence 1 of the shadow lemma: "When `v >= min(L,R)` one shadow is outside the target and the constant colouring glues" (L206-208). Exact.
12. E2: "at every C2 failure the minimum number of uncovered columns is 1 (checked: 178 of 178 failures at m17/m19/m23 with `L+R > F-6`)" (L209-210, L509-511; "Forced by the constant colouring; the content is that it is never 2").
13. E3: "at every one of those 178 failures some optimal colouring leaves a SHADOW uncovered (178 of 178)" (L211-212, L512-513).
14. The move lemma (P3): "Recolouring one gear from left to right translates the columns it inspects by exactly `+v` ... `g`'s coverage of `j` survives the move iff `g` strikes both `c` and `c+v`, which ... happens iff `v = 0, +d_g` or `-d_g (mod g)`"; three cases: padded (changes nothing, can never cover the right shadow), letter (exactly one of the two teeth survives), otherwise "not one strike of `g` survives". Status: "proved" (L216-226); "Proved above from the chain law" (L415-416).
15. Corollary (where L4 bites): "If `L + v > F(M)` then by L4's sole-striker corollary (docs/proofs/19) every gear is the sole striker of some column of `(x_0, x_2) \ {x_1}`" (L228-230). Status: from L4, cited.
16. (P4) The single-move criterion: "A glue with one move exists iff some gear `g` striking `x_2 + v` re-covers, at its right phase, every target column it alone held at its left phase. With L4 this says: at any run with `L + v > F(M)`, every gear holds a column alone, so the moved gear must satisfy `v = +-d_g (mod g)` and have all its sole columns on the surviving tooth." (L417-420). Listed under "What can be proved, exactly" (L408).
17. The letter condition measured on hard runs with `L+R > F-6`: C2 rate with a shadow-striker in `Leg(v)` against without: 13/15 against 9/11 (m17), 39/52 against 7/24 (m19), 18/85 against 6/83 (m23) (L236-240); "a real discriminator (a factor 2.6 at m19, 2.9 at m23) and nowhere near sufficient" (L255-256). Per-`v` table L244-253; worst cell m23 `v = 7`, 6 of 88 (L256-257). Measured.
18. The 20 residuals: "Every one of the 20 has `v < min(L, R)`; every one has several gears that are sole strikers on both flanks ...; every one has a unique uncovered column, always a shadow." (L261-265). Measured.
19. Wider classes on the 20: "C2+1 closes 8 of 20 and C2+2 closes 6 more (14 of 20), all at loss 0; the six that resist both are exactly m23's `v = 7` group"; `Cs` "loss 0 at 8 of 20, loss `<=3` at 10, loss 6 at 4, and nothing at `t <= 10` at 2"; "`Cx` closes 19 of 20 outright at loss 0"; the twentieth by its mirror image (L290-296). Measured.
20. "the opening set is closed under `k -> -k` (file 03 (c))" (L295-296). Cited.
22. m29 `(18, 10, 30)` at `x_0 = 278620515`: `N(10) = 48 = F + 5`; "No colouring, no colouring with up to three free gears, and no overlap `t <= 12` certifies it." (L316-322). Measured (exact solver).
23. Family rates (table L329-337): family pooled trivial 100% at m13, m17, m19; family pooled HARD 4/29 (13.8%), 100/698 (14.3%), 176/2134 (8.2%); real HARD 2 of 4 and 10 of 16; members with a law exception (`N(v) > F_2`, `v>=6`) 3/180, 11/200, 12/200. At m19 on the 223 of 400 members with at least 10 hard attaining runs: pooled 340/3608 = 9.4%, "exactly 1 of the 223 members matches or beats the real machine's 62.5% -- the real machine sits at the 99.6th percentile" (L339-342). Measured.
24. `|Leg(v)|` typical for the real machine: "2000 random members per cell: `P(|Leg| >= real)` is 0.80, 0.24, 0.83, 1.00 at m17 for `v = 6,7,8,10`, and 0.51, 0.40, 0.52, 0.32 at m31" (L344-347). Measured.
25. `N*(S)`: "Least `S >= 6` with `N*(S) > F_2`: 12 at m13, 7 at m17, 6 at m19, 6 at m23; and `max_{S>=6} N*(S) = 22, 30, 41, 54` against `F_2 = 16, 25, 31, 39`" (L359-360). Measured.
28. E5: "`N(v) <= F_2(M)` for `v >= 6` (2g.i's law) re-confirmed independently at m29 and m31 on full periods by this branch's chunked pass: 0 exceptions, tight once (`N(7) = 55 = F_2` at m29; `N(7) = 66` against `F_2 = 68` at m31)" (L516-518). Measured.
29. The residue-level content: "the glue works iff the middle gap `v` is a letter of a gear that strikes the column `x_2 + v`" (L401-402). Stated in the mechanism section; no status tag (the proved form is P4, item 16).
32. The pair statement `F_2 <= F + q'` (L446, stated); the strengthened pair statement `F_2 <= F + a`, "stronger than the pair statement by exactly `b = q' - a`, and false at two of seven rungs" (L447-449).
34. Sieve setup facts: m29 has 1,078,282,205 columns, m31 has 33,426,748,355 columns; "The covering test itself needs no period at all: it reads only `x_0 mod g` for each gear" (L97-103).

## Regularities whose mechanism is open

1. The real teeth on the hard glue rate: 62.5% at m19 against a pooled 9.4%, 99.6th percentile of 223 comparable members; 128 of 148 (m17) and 196 of 198 (m19) family members below the real rate (L336, L339-342). "So the real machine's advantage on this certificate is measured and its cause is not found." (L349-350); "the one live puzzle" (L542-544); "the first quantity on the tree where the real machine sits in the upper tail of the symmetric-tooth family rather than in the middle" (L494-496).
2. The `J`-run outer law E4: 0 exceptions in 3,278,972 `J`-runs, `J = 3..8`, m13..m23, "and the maximum falls with `J`" (L374, L487-489). mechanism: open; the document's reading is "the `F_2` cap is really a statement about runs of wide gaps, not about pairs of openings" (L541-542).
3. `N(v) <= F_2(M)` for `v >= 6`: 0 exceptions on full periods to m31, tight once (L516-518). "it is still exceptionless to m31 -- but it now has no constructive route" (L536-538).
4. All 20 C2 failures on the attaining runs at m13..m23 sit at `v in {6,7,8,11}` (L71-72, L124-129). mechanism: open for that set of `v`.
5. "the six that resist both are exactly m23's `v = 7` group" (L290-291); the only attached facts are "`Leg(7) = {5, 11}` and gear 7 is padded" (L256-257).
6. `Cx` closes 19 of 20 residuals at loss 0 (L292-293): a partner opening exists at which the same two-colouring works. mechanism: open for the existence of the partner.
8. "the certificate never needs more than one move when it works at all (756 of 786 successes use zero ...; almost all the rest use one)" (L397-398), "at most three ever" (L486). The document attaches "the feasible region is a point" (L399) to it.
9. C2 succeeds on hard runs with NO shadow-striker in `Leg(v)`: 9/11 (m17), 7/24 (m19), 6/83 (m23) (L236-240). The table's read is "nowhere near sufficient" (L255-256); these successes are not discussed further.
10. "The small gears' teeth explain only a sliver: grouping the m19 members by `v_5` gives 10% (`v_5 = 1`, the real value) against 7%, and by `v_7` gives 11% (`v_7 = 1`, real) against 6-8%." (L347-349). Measured; mechanism: open.
11. `F_2 - F = 4, 5, 7, 6, 5, 12, 10` at m11..m31, positive at every rung (L440, L457). Used as data; mechanism: open.
13. Least `S >= 6` with `N*(S) > F_2` is 12, 7, 6, 6 at m13..m23 (L359). Measured.
14. "the proportion of hard runs rises with the machine" (L159-160) and of the exact residual configuration "its frequency rises with the machine" (L434). Measured trend, mechanism: open.

## Construction arguments

1. The hole cannot be covered: "under the left base `h` is the column `x_1` and under the right base it is `x_2`, both openings" (L35-36). Complete.
2. The certificate: "By CRT there is `z` with `z = b_g (mod g)` for every gear; then column `z + j` is blocked in `M` exactly when offset `j` is covered ... Complete.
4. The trivial case: "When `v >= R` the constant colouring "all gears left" already glues (its pattern IS the run: blocked `x_0+1..x_1-1`, the opening `x_1`, then `x_1+1..x_1+R-1`, all inside the middle gap); when `v >= L` "all gears right" glues." (L138-141). Complete; "Every trivial run succeeds -- necessarily, since the constant colouring works there." (L155).
5. The shadow lemma proof: "Offset `j` is invisible to the left iff `x_0 + 1 + j` is an opening. The openings in `[x_0+1, x_0+T]` ... are `x_1` and `x_2` only ... Every other offset has at least one candidate on each side. QED" (L194-199). Complete. It ends at "the covering problem is exactly the problem of covering the TWO shadows at once, plus not losing anything else" (L207-208) and "The glue's whole task is to buy one column." (L212).
6. The move lemma (L216-226): a padded gear "can never cover the right shadow, because `x_2 + v = x_2 (mod g)` and `x_2` is an opening"; a letter gear keeps one tooth; any other gear, "its coverage is replaced by a disjoint set". Complete.
7. Where L4 bites (L228-232): "Moving such a gear destroys that column unless the move is survivable, i.e. unless `v` is a letter or a pad of that gear. So at an extremal run every move must be paid for, and the payment cascades." Stopped there; the cascade is then measured (L234-257), not bounded.
8. Why a shared sole striker is not the obstruction: "a left-flank column solely struck by `g` can still be covered by a DIFFERENT gear coloured right, which strikes the column `v` further on" (L263-264). Complete.
10. The mechanism "stated once" (L384-399): "The covering problem is not "two flanks that need different gears". It is one column." Steps 1-4: the all-left colouring covers all but the hole and the right shadow; a recoloured gear's strikes survive only if `v` is `0` or a letter; "By L4, once `L + v > F(M)` every gear holds at least one column alone, so every move must be compensated, and the compensation is another move, which must itself be compensated"; "There is no reservoir of colourings to draw on: the search space is `2^{|G|}` but the feasible region is a point."
11. The exact residual (L430-434): the right shadow struck only by gears for which `v` is neither `0` nor a letter, and every such gear holding a target column alone "(guaranteed by L4 once `L + v > F`)".
13. Depth 3 (L438-444): "The loss of one letter enters because the middle can be as large as `b = q' - a`, so only `q' - a` of the budget's `q'` is spent on the middle and the leftover `a` must absorb the whole of `F_2 - F`."
14. The glue plus the pair statement (L446-450): substituted it "overshoots the budget by `b`".
15. Depth 4 (L452-462): "the reason is structural and depth-independent: part (i) of the glue lemma forces one open column in the glued object at every depth, so every glue bound is an `F_2` bound, never an `F` bound."
16. The cross glue (L298-299, L427-428): "a certificate that searches the period, which is a different kind of object from a certificate read off the run"; "so it does not reduce anything." Stopped there.
17. The single-move criterion with L4 (L417-420): "the moved gear must satisfy `v = +-d_g (mod g)` and have all its sole columns on the surviving tooth." Complete as stated.
18. The mirror: "the opening set is closed under `k -> -k` (file 03 (c)), so the bound is certified for all 20" (L295-296). Complete.
19. "The covering test itself needs no period at all: it reads only `x_0 mod g` for each gear, which is why the deep rungs are as cheap as the shallow ones." (L101-103). Complete.

## The owner's words

None attributed to the human. Statements the document works from, with their sources:

## Open leads

1. "The `J`-run outer law is the object to take forward: it is the same cap holding to depth 8 with a wide-middle condition" (L540-542). Not picked up in this document. Its measured reach is m13..m23 (L488); it is not run at m29 or m31 here.
2. "The family percentile is the one live puzzle: the real teeth do something for this certificate that random symmetric teeth do not, and it is not the letter count." (L542-544); "its cause is not found" (L350).
3. The exact residual configuration: "There is mechanism: open on the tree that forbids this configuration, and its frequency rises with the machine." (L433-434).
4. `N(v) <= F_2` for `v >= 6`: "untouched -- it is still exceptionless to m31 -- but it now has no constructive route" (L536-538).
5. "a proved reduction of the whole `N(v) <= F_2` question to a two-column residue coincidence (section 3)" (L466-468). Delivered; nothing later in the document picks it up.
6. `Cx` "cannot be evaluated at m29 or m31 at all" (L579-580); the twentieth shallow residual's partner "was not found in 60,000 sampled partners" (L294).
7. Search limits as stated: free gears up to 3 and overlap `t <= 12` at the deep residuals (L321-322); `t <= 10` at the shallow ones (L277, L282); only "Six deep residuals, chosen at the extremes" were examined (L304).
8. The four-run bookkeeping difference against 2g.i (L132-134): noted, cause not given.
9. The family was run at m13, m17, m19 only (L329-337); the 400-member m19 set appears at L339 against "200" in the table head.
10. "Outputs in `research/anchor235/r46/results/` (gitignored)" (L111); full gear-by-gear tables only in `results/resid.txt` (L265).
