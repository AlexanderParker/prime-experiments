# research/proof/engine_laws_m37.md

## Objects

1. **Machine `M = {5..y}`** (L21-23): "period `P = prod_{5<=g<=y} g`, column `k` is the pair `(6k-1, 6k+1)`; gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`."
2. **Max-gap convention, `F(M)`** (L22-23): "a gap is the distance between consecutive openings, cyclically over the period; `F(M) = max gap`."
3. **`N(v)`** (L24-25): "for a realised gap size `v`, the maximum over gaps of size `v` of (left neighbour gap + right neighbour gap)."
4. **`F_2(M)`** (L25-26): "the largest sum of two gaps sharing an opening."
5. **The `J`-run outer quantity** (L27-28): "for `J` consecutive gaps `g_1..g_J` with every one of the `J-2` middles `>= 6`", the sum `g_1 + g_J`.
6. **`D_k(M)`** (L29): "the table of realised `k`-windows of consecutive gap sizes."
7. **Census `c(d)` and the first-hit record `F_range(N)` (W32 / L32)** (L30-32): "full-period census `c(d)` = the number of gaps of size `>= d` per period, the record on a range of `N` columns is `F_range(N) = max{d : W / c(d) <= N} - 1`."
8. **The window of `{5..y}`** (L35-36, L39-40): "the columns `k` with `6k-1 > y` and `6k+1 < y'^2`, `y' = nextprime(y)` -- the range `{5..y}` certifies." "The window is the **phase-zero** translate: it starts at the origin of the period."
9. **The section** (L36-37, L326): "the window's new part, the columns with `6k-1 > y^2`"; "`(p^2, q^2)`, `q = nextprime(p)`; the engine is `{5..p}`."
10. **`F_W(y)` and `F_sec(p)`** (L37-39): the records in the window and the section; "the openings of `{5..y}` are exactly the twin pairs, so the record there is a twin gap in columns."
12. **`u45_sieve.py`, the reference direct sieve** (L100-104): sieves the full period in column chunks and streams the cyclic gap sequence through four accumulators (gap spectrum, `F_2`, `N(v)`, `J`-run outer maximum for `J = 3..8`).
13. **The descending scan (`u45_outer.py`)** (L115-119): "every word whose adjacent pairs all lie in `D_2(m37)` is enumerated (a complete superset of the realised `J`-windows), sorted by descending outer sum `g_1 + g_J`, and each is decided by the free-phase covering instrument ... The first realised word is therefore the exact maximum."
14. **`u45_member.py`, third decider** (L132-135): "The same covering problem decided by the census DP of 1.4 rather than by search, which also returns the exact NUMBER of columns of the period at which the window occurs."
15. **`D_3(m37)`** (L124-125, L141-157): 30,325 rows, built by `u45_d3.py` running "the r61 operator unchanged from `|D_17(m23)| = 5,345,804`"; "the object `order_law_37_41.md` 2.2 had to do without" (L157).
16. **The exact full-period census as a covering count (`u45_census.py`, "NEW instrument")** (L159-169): "`c(d) = #{ (r_g)_g : no gear strikes offset 0, every offset 1..d-1 is struck by some gear }` which is a dynamic programme over the gears whose state is the set of offsets not yet struck, with equal masks collapsed".
17. **The random-translate control** (L193-196): "the record over random translates of the same gear set and the same length, drawn exactly by taking one uniform residue per gear (CRT), 200,000 translates per rung."
18. **The phase-zero prefix `[0, N)`** (L447-449): "the record over the phase-zero prefix `[0, N)` of the engine's own period -- the same object the wheel table measured".
19. **Gear 5's weight** (L217-218, cited from `neighbour_profile.md`): "`w(s mod 5) = 3, 1, 2, 2, 1` making `v = 7` the first common size at or above 6".
20. **The inherited record** (L478-488, L557-563): "a window's record is the previous window's record unless the new section beats it."

## Laws, each with its status

1. **`N(v) <= F_2(M)` for every realised `v >= 6`** (law of node 2g.i; L26). Status: "FACT, exact, no proof, no constructive route since `glue_covering.md`" (L577). Measured: "now exceptionless at eight machines" (L574-575). At m37: "`max over realised v >= 6 of N(v)` at m37 is `87`, against `F_2(37) = 90`" (L204), at `v = 10`, witness `(60, 10, 27)` and mirror "the only two" (L79, L209), "by two independent routes" (L79, L211-214).
2. **The `J`-run outer law `g_1 + g_J <= F_2(M)`** (L27-28). Measured: "**0 exceptions to `g_1 + g_J <= F_2(M)` anywhere**: six machines at `J = 3..8` and m37 at `J = 3, 4` (`J = 5` still scanning), and at m29 and m31 the count is every `J`-run of a full period (214,708,725 and 6,226,553,025 gaps)" (L237-239). m37 `J = 4`: exact maximum 82, witness `(10, 8, 8, 72)` (L80, L253). m37 `J = 5`: "`max(g_1 + g_5) <= 105` at m37 -- **not yet inside `F_2 = 90`**" (L264); "17,483 exact decisions, 0 realised, 57,064 words undecided" above 90 (L268). Table of all machines L226-234; witnesses L243-253.
3. **The recorded ladder** (gate, L106-111): `F = 7, 11, 18, 25, 34, 43, 58`, `F_2 = 11, 16, 25, 31, 39, 55, 68` at m11..m31; gap counts `135, 1,485, 22,275, 378,675, 7,952,175, 214,708,725, 6,226,553,025`; `max_{v>=6} N(v)` row `10, 12, 21, 28, 35, 55, 66` at `v = 6, 6, 7, 7, 7, 7, 7`. Status: direct sieve, reproduces recorded values.
4. **Closure ladder to m37** (L148-156): `F = 43, 58, 88` at rungs 23->29, 29->31, 31->37; `F_j(37) = 88, 90, 97`; `|D_3(m37)| = 30,325`; `loss = 0`, `over0 = 0` at every rung. Status: computed, "Every gate of `ladder_closure.md` 2 and 3.1 reproduced" (L154).
5. **Sub-window and mirror closure** (L120-122): "every 3-subwindow and 4-subwindow of a realised word is realised, and a word and its reversal are realised together (the machine is symmetric under `k -> -k`)". Status: stated as exact pruning; no kernel name.
6. **`c(d)` is a covering count** (L161-169). Status: derived in the text by CRT; gated by (i) the complete gap spectrum of m11..m31 "reproduced exactly", (ii) the m37 spectrum "all 75 values and the total 217,929,355,875", (iii) all 20 published census counts of W32's eight-gear wheel and all three published predicted first-hit ladders "entry for entry" (L171-187).
7. **Decider agreement** (L127-130, L136-138): at m37 all 2,053 dictionary pairs returned realised and 200 sampled non-dictionary pairs not realised, "0 failures in either direction"; all `33^3 = 35,937` m23 triples put to both deciders, "0 disagreements", "3,135 realised, which is `|D_3(m23)| = 3,135` exactly".
8. **W32 / L32 first-hit law** `F_range(N) = max{d : W/c(d) <= N} - 1` (L30-34). Status by range:
- on three manifold wheels: "Measured within one unit at 19 of 21 checkpoints" (L32-33);
- engine's window `y = 7..53`: "Within one unit at 4 of 13 rungs", misses to +14, truth above prediction at 11 of 13 (L321-322; table L299-313);
- conservative window `(y, y^2]`: "within one unit at 5 of 13 and missing by up to **+13**" (L319);
- section records `p = 7..199`: within one unit 5 of 43, within two 10 of 43, above 33, below 8, equal 2, mean +5.37, range -6 to +18 (L430-437);
- engine's phase-zero prefix: "At `N >= 10^5` the engine obeys W32 to within one unit at 12 of 13 checkpoints and within two at 13 of 13 ... At `N = 10^3` it misses by +6 to +10 at every machine" (L467-468);
- final status: "closed as a law on the engine and replaced by the regime boundary" (L584-585); "W32 is a large-`N` law with a measured regime boundary" (L555).
9. **First-hit prediction is below the median random translate** at 13 of 13 window rungs, by `1, 1, 1, 2, 2, 2, 3, 3, 2, 3, 2, 1, 3` (L413-414), and at 40 of 43 section cuts, by 0 to 4 (L438). Status: measured, 200,000 translates per window rung (L392), 20,000 per section cut (L344-345).
10. **The window as a translate** (L416-418): "an ordinary translate from `y = 37` up (percentile 13% to 36%) and an outlier only at `y = 23, 29` (99.3rd and 97.9th). At `y = 13, 17` the window's record is *below* typical". Section record "inside the 95th percentile of random translates" at 41 of 43, exceptions `p = 23` (0.2%) and `p = 47` (4.0%) (L439). Status: measured.
11. **Opening count ordinary** (L420-422): twins in the window against the mean over translates, "ordinary at every rung from `y = 23` up". Status: measured.
12. **The inherited record** (L482-485): "the same gap, columns 110 to 135 -- the twin pair `(659, 661)` to `(809, 811)` -- is the record of the window at `y = 23, 29, 31, 37, 41, 43`, six consecutive rungs, and columns 397 to 425 is the record at `y = 47` and `53`." Status: read off the table L299-313.
13. **Slack of the outer law** (L510-512, L579-580): `F_2 - outer` at `J = 3` is 0 at m29, 2 at m31, 3 at m37. Status: measured.

## Regularities whose mechanism is open

1. `N(v) <= F_2(M)` for `v >= 6`: 0 exceptions at eight machines; "no proof, no constructive route" (L577);
2. The `J`-run outer law: "0 exceptions ... anywhere" (L237); no proof given in the document.
3. The `J = 3` cell is nearly tight at every measured machine (`F_2 - outer` = 0, 2, 3 at m29, m31, m37) while deeper cells are slack; listed as "Genuinely open": "why the `J = 3` cell is nearly tight at every machine" (L630-632). (A one-line reason for the slack growing with `J` is given at L512-513; see g.5.)
4. The m37 maximiser `(60, 10, 27)` has span `97 = F_3(m37)`, "so the widest neighbour sum at m37 sits on the widest realised 3-window there is" (L209-210). mechanism: open.
5. Position of the maximising middle: `v = 6, 6, 7, 7, 7, 7, 7` at m11..m31, then `v = 10` at m37 with `v = 7` reaching only 79 (L216-220). The gear-5 mechanism "does not survive the rung" (L219); open item (iii) at L633-635.
6. The window is an outlier among translates only at `y = 23, 29` (99.3rd and 97.9th percentile, L416-417); the section at `p = 23` sits at 0.2% and `p = 47` at 4.0% (L439). The gap at columns 110-135 that causes it is identified (L482-484) but mechanism: open for why that gap is where it is.
7. At `y = 13, 17` the window's record is below typical (`P(record >= F_W)` = 1.000 and 0.978, L399-400, L417-418). mechanism: open.

## Construction arguments

1. **Covering count for `c(d)`** (L161-169): "offset `o` of the window `[0, d-1]` is struck by `g` iff `o = +-u_g - r (mod g)`, so the struck set of a gear depends only on its own residue, and by CRT the residue vector runs over the product of the `Z_g` exactly once per period. Hence `c(d) = #{...}`". Carried through to an instrument.
2. **Sub-window and mirror pruning** (L120-122): "every 3-subwindow and 4-subwindow of a realised word is realised, and a word and its reversal are realised together (the machine is symmetric under `k -> -k`)". Used to make the descending scan exact.
3. **Openings in the window are twins** (L37-38): "In either range the openings of `{5..y}` are exactly the twin pairs, so the record there is a twin gap in columns."
4. **Gear-5 weight places the maximising middle** (L216-218, cited): "gear 5's weight `w(s mod 5) = 3, 1, 2, 2, 1` making `v = 7` the first common size at or above 6".
5. **Slack grows with `J`** (L512-513): "the deficit grows with `J` because every extra middle costs at least 6 columns of span that the outer pair cannot have."
6. **The nested window inherits its record** (L478-488): "The windows of the engine are **almost nested**: the left edge `6k-1 > y` sits at column 2 at `y = 7` and creeps only to column 10 at `y = 53` ... Each window therefore contains all of the previous one except a handful of columns at the bottom. So the record of a window is the record of the previous window unless the new section beats it."
7. **The first-hit formula is biased low at small `N`** (L497-502): "`W/c(d) <= N` sets the expected number of gaps of size `>= d` in the range to one and calls that the record. For a range of a few hundred columns the record's distribution is wide ... and the median of that distribution sits above the point where the expectation is one."

## The owner's words

None attributed to the owner in this document. One quoted sentence whose speaker is the cited document `top_machine_2.md` 3.7, not identified as the owner: "the exactness is the finding, and it is the thing to try to break." (L33-34).

## Open leads

1. The `J = 5` cell at m37: "`J = 5` still scanning" (L238); "**The `J = 5` cell at m37 is therefore the one part of U4 this lane did not close**" (L270); "An attack is either a better decider at that span (the counting DP of `u45_member.py` needs 27 million states there) or `D_4(m37)`, which would need `K_4(31 -> 37)` and therefore a base dictionary at m23 deeper than 17." (L622-624)
2. The outer law at `J >= 6` at m37 (L625).
3. The census beyond `p = 199` for the section scan (L626; L427-428 "the next cut, `p = 199 -> 211`, needs a record of about 50 columns and the state set leaves the budget").
4. "a proof of `N(v) <= F_2(M)` for `v >= 6`" (L629).
5. "why the `J = 3` cell is nearly tight at every machine ... an attack would ask which 3-runs attain `F_2` and whether the attaining pair can always be separated by a gap of 6 or more." (L630-633)
7. Register edit proposed, not shown done: "W32's entry in the law register should carry the rider **\"measured at `N >= 10^4`; low by 1 to 3 units at `N` of a few hundred, and low by up to 14 on the engine's own window, which is nested\"**" (L585-587).
8. "A bound on `F_W(y)` itself" (L627-628), named as face E and not taken further here.
