# research/proof/separability.md

## Objects

1. Machine, gears, teeth, strike (L37-38): "Machine `M = {5..q}`, gears `G`, `u_g = 6^{-1} mod g`, teeth `T_g = {u_g, -u_g} mod g`; gear `g` **strikes** column `k` iff `k mod g in T_g`."
2. Separation `d_g`, short arc `D_g` (L39-43): "`d_g := 2 u_g mod g`, the distance between the two teeth"; "`D_g = min(d_g, g - d_g)` for the short arc, `D_g = (g +- 1)/3` always".
3. Random symmetric-tooth member / the family (L43-44): "teeth `{w, -w}` with `w` uniform in `1..(g-1)/2`".
4. 3-run `(x_0, L, v, R)` (L45-46): "four consecutive openings `x_0 < x_1 < x_2 < x_3` with `L = x_1 - x_0`, `v = x_2 - x_1`, `R = x_3 - x_2`".
5. Left flank `Lam` and right flank `Rho` (L46-49): "`Lam = [x_0+1, x_1-1]` (`L-1` blocked columns)", "`Rho = [x_2+1, x_3-1]` (`R-1` blocked columns). The middle gap's interior `(x_1, x_2)` is NOT part of either flank."
6. Blocking assignment (L50-53): "A choice, for each column of `Lam`, of a gear that strikes it, and for each column of `Rho`, of a gear that strikes it. `A` = the gears used on `Lam`, `B` = the gears used on `Rho`."
7. The shared number `s(run)` and "separable" (L54-56): "`s(run) := min |A n B|` over all blocking assignments -- the minimum number of gears that must strike BOTH flanks"; "`s = 0` is **separable**."
8. The used number `u(run)` (L57): "`min |A u B|` among the assignments attaining `s`".
9. The separation index (L58): "`sigma(run) := s / u`".
10. The raw overlap `ov(run)` (L59): "the number of gears that strike both flanks (`ov >= s` always)".
11. The separation certificate (L60-65): if `s = 0`, CRT point `z` with `z = x_0 (mod g)` for left gears and `z = x_2 - L (mod g)` for right gears; certifies `F_2(M) >= L + R`.
12. The graded certificate and its loss `c(run)` (L66-70): for a colouring `sigma : G -> {left, right}`, `a`, `b` the longest struck blocks adjacent to `x_1`, `x_2`; "`c(run) := (L + R) - max_sigma (a + b + 2) = (L-1-a) + (R-1-b)`".
13. `J`-run version (L71-73): "the flanks are the interior of `g_1` and the interior of `g_J`".
14. Trivial / hard split of attaining 3-runs (L92-93, L140): hard = "`v < min(L,R)`, the ones with content"; trivial = "`v >= min(L,R)`".
15. Movable gears `Leg(v) u Pad(v)` (L105-107): "the move lemma's movable gears: `v = +-d_g` or `v = 0 (mod g)`".
16. Minimal covers / `all_min_shared` (L152-155): `s` computed "by enumerating the MINIMAL covers of each flank ... and taking `min |A n B|` over all pairs".
17. Counting floor / knapsack test (L223-227): "`a_g`, `b_g` be the number of left- and right-flank columns gear `g` strikes. Separation needs a partition `G = A u B` with `sum_A a_g >= L-1` and `sum_B b_g >= R-1`".
18. Capacity `S(M)` (L244): "`S(M) = sum_{g in M} 2/g`".
19. Forced gear (L252-254): a gear "in EVERY minimum shared set of EVERY hard run"; per-gear forced count.
20. Arcs, phase, arc condition (L277-282): "the left flank is the arc `A = [0, L-2]` and the right flank the arc `B = [L+v, L+v+R-2]`, both read mod `g`. With teeth `{t, t+D}` and phase `alpha = (t - x_0 - 1) mod g`".
21. Window `W` (L285): "the separation must lie in the window `W = [v+2, L+v+R-2]`".
22. Expected shared gears per run (L306): "`E[ov] = sum_g P(both)`".
23. Record stretch read as a `J`-run of every lower machine, layers (L326-328).
24. Divisor form of the letter set (L367): "**Leg_real(v) = { g : g | 3v-1 or g | 3v+1 }, minus the pads.**"
25. Move cost of the letter set (L377): "`W(v) = sum_{g in Leg(v)} 2/g` (small = the movable gears hold few flank columns, so moving one is cheap)".
26. SEP-c and GLUE-c (L400-401): "SEP-c (this branch's certificate, on the real flanks) and GLUE-c (2g.i.a's C2, graded by the longest covered block around the hole)".
27. Matched cell (L446): "cell `(v, slack = F_2 - (L+R))`".

## Laws, each with its status

1. `3 d_g = 1 (mod g)` at every gear; `d_g = (g+1)/3` when `g = 2 (mod 3)`, `(2g+1)/3` when `g = 1 (mod 3)`; "the real teeth divide every gear's period in the ratio 1 : 2" (L39-43). Status: derived in the definition ("Because `3 d_g = 6 u_g = 1 (mod g)`").
2. Separability implies the glue: `s = 0` gives `F_2(M) >= L + R` (L60-65). Status: proved by the CRT construction in section 0; X1 "**146 of 146** separable attaining runs, m13..m31. (Proof in section 0; the verification is an instrument check.)" (L571-572).
3. Graded certificate `F_2(M) >= a + b + 2`, and "`c = 0` iff `s = 0`" (L69-70). Status: X2 "**862 of 862** attaining 3-runs with `v >= 6`, m13..m31" (L573-574; L412).
4. Instrument gate (L138-141): attaining-3-run counts with `v >= 6` "**48, 90, 124, 188, 148, 264 at m13..m31** -- exactly 2g.i.a's counts"; trivial/hard split "48/0, 86/4, 108/16, 168/20, 126/22, 220/44". Status: measured, matches the parent.
5. Exactness of the minimum (L152-155): "shrinking a cover can only shrink the intersection, so the minimum is attained at a pair of minimal covers". Status: argued in one line.
6. X3 (L575-576; L179, L196): "No hard attaining run is separable. **0 of 106** (real, m17..m31) and **0 of 2832** (family, m17 and m19, 400 members drawn)." Status: measured, 0 exceptions.
7. Separable runs live on trivial runs only: 146 of 756 trivial separable (L171, L521-522). Status: measured.
8. Used number is the whole gear set at almost every hard run (L175-177): "`u = 6` at 16 of 16 at m19, `u = 8` at 20 of 22 at m29, `u = 9` at 38 of 44 at m31". Status: measured, exceptions 2 of 22 and 6 of 44.
9. Counting floor (L239-240): "**104 of 106 real hard runs and 1393 of 1393 family hard runs are counting-infeasible**; the two m31 exceptions pass the count and are still not separable." Status: measured, 2 exceptions (m31).
10. Capacity values (L244, L478-480): "`S(M) = ... 1.0214, 1.1390, 1.2443, 1.3312, 1.4002, 1.4647` at m13..m31"; "`S` first exceeds 2 at **y = 109** (`S = 2.0152`)". Status: computed.
11. X4 (L262-263, L577-578): "At least one of gears 5, 7 lies in every minimum shared set of every hard attaining run. **106 of 106**, m17..m31." Gear 5 alone "forced at 104 of 106" (L492-493). Status: measured.
12. X5 (L269-270, L579-580): "No hard attaining run has a minimum shared set made only of movable gears (letters or pads). **0 of 106**, m17..m31." On the trivial runs "an all-movable minimum shared set exists at 258 of 708 runs" (L272). Status: measured.
13. X6, arc condition (L280-282, L581-582): "`( [alpha]_A or [alpha+D]_A )  and  ( [alpha]_B or [alpha+D]_B )`" decides whether a gear strikes both flanks. "**2702 of 2702** (run, gear) cells, m13..m23." Status: measured, 0 exceptions; called "The exact condition".
14. No exemption for the real teeth on record-class runs (L286-288): the exemption "needs `g < 3(v+2)` and `g > 1.5(L+v+R-2)` at once, i.e. `v > L+R-6`, which is the peel-bound region". Status: argued; called "the proof that the real teeth get no exemption" at L536-537.
15. X7 (L315-318, L583-584): "On hard attaining runs, `P(gear strikes both flanks)` at the real separation is at least the mean over all separations. **256 of 256** (run, gear) cells, m17..m23." Also "The real separation is above the family average at every gear of every machine" (L315). Status: measured.
16. `E[ov]` real against random (L310-313, L540-541): "2.15 vs 2.01 (m13), 2.47 vs 2.29 (m17), 2.45 vs 2.28 (m19), 4.14 vs 3.86 (m23)". Status: measured.
17. X8 (L367-368, L585-586): "`Leg_real(v) = {g : g | 3v-1 or g | 3v+1}` minus the pads. **400 of 400** values `v = 1..399` over gears 5..199. (Proved: `3 d_g = 6 u_g = 1 (mod g)`.)" Status: proved, and verified.
18. X9 (L341-342, L587-588): "At the top layer of a record stretch, the layer's own top gear is not in the minimum shared set. **10 of 10** record stretches, m17..m31." Status: measured.
19. Shared number down the layers of a record (L351-353): "`s = 0, 0, 0, 2, 2, 4, 4` at layers 5, 7, 11, 13, 17, 19, 23 for m29's first record, and `s = 0, 1, 0, 0, 2, 2, 4, 4` at layers 5..29 for m31's"; restated as "rises monotonically with the layer" at L550. Status: measured on two records.
20. The resistant run is a record (L358-361, L553-556): "`21844264615 mod 1078282205 = 278620515`"; m31 record class at `x = 21,844,264,615` has layer-29 word `(18, 10, 30)`. Status: exact arithmetic identity, "One exact connection, new".
21. X10 (L589-590): "Every trivial attaining run has GLUE-c loss 0. **756 of 756** -- the peel bound, cited, not re-derived."
22. GLUE-c loss on hard attaining runs (L413-414, L558-559): "max GLUE-c loss 1, 4, 5, 18, 24 at m17..m31", mean 9.91 at m29. Status: measured.
23. Resistant run numbers (L416-419): m29 `(18, 10, 30)` at `x_0 = 278,620,515`: "`s = 4`, `u = 8`, `sigma = 0.500`, `ov = 8`", minimum shared set `{5, 7, 13, 17}`, "SEP-c loss 17 (certifies `F_2 >= 31`)", "GLUE-c loss 8 (certifies `F_2 >= 40`)", `F = 43`, `L + R = 48`. Status: measured.
24. Chain-budget margins (L421-423): "`F_2 - F - a` is already `0, -1, +1, -2, -5, +2, -2` at m11..m31 (2g.i.a section 5)". Status: cited.
25. Matched-cell glue rates (L448-454): m17 cell `(6, 8)` family 2 of 8 = 25.0%, real 2 of 4; m19 cell `(6, 9)` family 6 of 20 = 30.0%, real 10 of 14; m19 cell `(7, 3)` family 0 of 10, real 0 of 2; "5 of 7 against `p = 0.30`, i.e. `P = 0.029`". Status: measured, 200 members per machine; "the cell rate is therefore known to about +-10 points" (L466-467).
26. Shape count of the real machine's hard attaining runs (L435-437): 1, 3 and 5 distinct `(L, v, R)` up to mirror at m17, m19, m23. Status: enumerated.
27. Real machine's percentile in `s` against the family (L191-195): hard runs 11.5 (m17) and 22.2 (m19); trivial runs 91.1, 92.5, 22.5 at m13, m17, m19. Status: measured, 179/200/200 members.
28. Band split of forced slots (L263-265): three smallest gears "1.000, 0.833, 0.700, 0.818, 0.970 at m17..m31 against the three largest 0.333, 0.417, 0.767, 0.424, 0.167". Status: measured.

## Regularities whose mechanism is open

2. The face-C exception at its matched cell (L452-462): real 10 of 14 against family 30.0%; "it has no separability mechanism behind it" (L462).
3. The shared number is constant across hard runs at m17 (3) and m19 (4) (L215), and `sigma` is constant 0.600 at m17 and 0.667 at m19 (L173-174). mechanism: open for the constancy.
4. At m23 the association of `s` with C2 "runs the wrong way" (L216-218): "C2 succeeds at 0 of 2 when `s = 4`, 2 of 12 when `s = 5`, 4 of 4 when `s = 6` and 2 of 2 when `s = 7`". mechanism: open.
5. m23 "is the one machine where the top band is forced more often than the bottom" (L266-267; repeated L611 "m23 is the one machine where this reverses"). mechanism: open.
6. Gear 17 is in every minimum shared set of every hard run at m19 (16 of 16) while gear 19 is forced at 0 of 16 (L257). mechanism: open for gear 17.
7. Both m29 records have the same minimum shared set `{5, 13, 17, 19}` and both m31 records the same `{5, 7, 13, 17}` (L336-339); the resistant m29 run also has `{5, 7, 13, 17}` (L417). mechanism: open.
8. The two m31 hard runs that "pass the count and are still not separable" (L239-240). reason: open for those two.
9. Per-`v` glue rates at m23 follow the cheap/expensive letter split (L393-395): "`v=6`: 16 of 40, `v=7`: 6 of 88, `v=8`: 2 of 40 ... the ordering matches -- cheap letters glue, expensive letters do not"; then "`W` is above the family mean as often as below, so it cannot be the source" (L395-396).
10. "The run that no local certificate can prove is the run the next gear fuses into the record" (L360-361). Stated as an exact connection; mechanism: open for why the resistant run and the record class coincide.
11. Family per-slack glue rates at m19 (L455-457): "0%, 0%, 0%, 10%, 27%, 0%, 0%, **29%**, 29%, 18%, 0%, 0%, 0% at slack 0..15, and the real machine sits at slack 9, one of the three highest". mechanism: open for the slack profile.

## Construction arguments

1. Teeth ratio (L39-43): "Because `3 d_g = 6 u_g = 1 (mod g)`, the real separation satisfies `3 d_g = 1 (mod g)` at EVERY gear ... **the real teeth divide every gear's period in the ratio 1 : 2.**" Stopped: complete as stated (L43).
2. Separation certificate (L60-65): by CRT pick `z`; "`z+L` is an opening (it is `x_1` modulo every left gear and `x_2` modulo every right gear, both openings)"; "So **separability implies the glue**".
3. Graded certificate (L66-70): "The same CRT point certifies `F_2(M) >= a + b + 2`."
4. Minimal covers (L152-154): "shrinking a cover can only shrink the intersection, so the minimum is attained at a pair of minimal covers". Stopped: complete as stated.
5. Counting floor (L240-248, L473-484): "covering a flank of length `n` needs gears of total capacity `sum 2/g >= 1`, and covering both flanks from disjoint sets needs 2, while the machine's whole capacity is ... always below 2 and rising only like `log log y`. So separability of two long flanks is impossible in every machine of this size, real or counterfactual." Uses "Gear `g` strikes about `2n/g` of the `n` columns of a flank" (L474).
6. Capacity pins separability (L488-491): "Its value is pinned by `S(M)`, which is the same for every member of the family. That is why the real machine sits at the 11th-22nd percentile in it and not in the tail: there is nothing for the teeth to be atypical about." Stopped there.
7. Arc window (L284-290): "When the whole run fits in one gear period (`L+v+R-1 <= g`) the two arcs are disjoint and this says: one tooth in each arc, so the separation must lie in the window `W` ... a gear with `D < v+2` and `g-D > L+v+R-2` can never strike both."
8. Wide teeth (L318-321, L499-502): "the admissible separations are `1..(g-1)/2`, the real one is `(g +- 1)/3`, so the real teeth sit at two thirds of the way to the widest possible separation, and wide teeth are MORE likely to put one tooth in each flank."
9. Top gears free (L493-498): "The top gears strike a flank once or twice and are free. So the two flanks separate at the top and are welded at the bottom ... the record's gluing gears are free of sharing precisely because they are too big to be needed twice."
10. Record pieces short then long (L353-355): "**A record's pieces are separable while they are short and become inseparable exactly when they become long** -- the counting floor again." Stopped there.
11. Why gluability is not separability (L507-512): "the glue never asks the left flank to be blocked by left gears. Offset `j` below the hole is covered by a left gear through the column `x_0+1+j` OR by a right gear through the column `x_0+1+j+v`, which is a different column."
12. Letter gears as divisors (L365-367): "`3 d_g = 6 u_g = 1 (mod g)`, so `v = +- d_g (mod g)` iff `3v = -+ 1 (mod g)`". Stopped: complete (X8, L585-586).
13. Family letter gears small (L373-374): "A random member has `v` as a letter of `g` with probability about `2/g`, so its letter gears are typically SMALL."

## The owner's words

none. The document quotes no instruction, idea or prediction of the human. (The phrase "following the clue" appears unattributed at L363 and L428.)

## Open leads

1. "The object to take forward is therefore not the flank pair but **how many gears carry no sharing obligation**" (L614-618).
2. The divisor form "is worth carrying: it says which gears the chain law makes movable, in closed form, for the real teeth only" (L633-634); Not picked up in this document.
4. "the cell rate is therefore known to about +-10 points" (L465-467).
5. The matched-cell table has rows for m17 and m19 only (L446-450); m23's five shapes are listed (L437) with no matched family cell.
6. The crossing point: the counting floor holds "for every machine up to `{5..107}`" and "`S` first exceeds 2 at **y = 109**" (L480-482). The document states nothing about machines at or above `{5..109}`.
11. The teeth sweep and the arc-condition check cover m13..m23 only (L277, L292-313); the family was scored at m13, m17, m19 only (L184-187).
