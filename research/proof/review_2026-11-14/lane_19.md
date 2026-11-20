# Lane 19 reader report (review 2026-11-14)

## Files and line ranges read

| # | path | range listed | read |
|---|---|---|---|
| 1 | research/proof/separability.md | 1-676 | 1-676, every line |
| 2 | research/proof/separation_drives_K.md | 1-691 | 1-691, every line |
| 3 | research/proof/shelves_cofactors_2026-09-23.md | 1-389 | 1-389, every line |
| 4 | research/proof/short_letter_row.md | 1-755 | 1-755, every line |
| 5 | research/proof/small_K_theorem.md | 1-339 | 1-339, every line |
| 6 | research/proof/spectrum_sum_rule.md | 1-614 | 1-614, every line |
| 7 | research/proof/spiral.md | 1-828 | 1-828, every line |

Coverage statement: every line in the lane 19 list was read, in the order listed, with the Read tool in consecutive chunks (4,292 lines in 7 documents). Nothing in the list was left unread. Nothing outside the list was read.

Item counts (numbered items per letter):

| doc | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| 1 separability.md | 28 | 28 | 11 | 0 | 15 | 11 | 14 |
| 2 separation_drives_K.md | 19 | 25 | 10 | 0 | 14 | 10 | 13 |
| 3 shelves_cofactors_2026-09-23.md | 30 | 59 | 12 | 0 | 26 | 14 | 21 |
| 4 short_letter_row.md | 22 | 31 | 12 | 0 | 14 | 13 | 14 |
| 5 small_K_theorem.md | 17 | 26 | 5 | 0 | 9 | 7 | 13 |
| 6 spectrum_sum_rule.md | 18 | 29 | 9 | 0 | 12 | 9 | 16 |
| 7 spiral.md | 28 | 59 | 15 | 25 | 27 | 20 | 35 |
| total | 162 | 257 | 74 | 25 | 117 | 84 | 126 |

Note on letter d: only document 7 attributes words to the owner (25 items). Documents 2, 3, 4 and 5 cite "the brief" (11 references in all, listed under d unnumbered and not counted), and no document in the lane says whether a brief's wording is the human's.

Item numbering: items are numbered per document and per letter (for example 1.b.3 = document 1, letter b, item 3). "L" followed by a number is a source line number in the document being reported.

---

## Document 1: research/proof/separability.md (lines 1-676, whole file)

Header: "Separability of flanks by gear (branch 2g.i.a.i, prover, 2026-09-05)" (L1). Parent node 2g.i.a (L3).

### a. OBJECTS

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
28. Move-classes of a shared gear (L417-418): "pad, stuck, stuck, stuck".

### b. EXACT LAWS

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

### c. UNEXPLAINED REGULARITIES

1. Glue is decided by shape at m19 and m23 with no mechanism given (L436-437): "ok at all 8 runs of (7,6,15); FAIL at all 8 of the other two"; "ok at all 8 runs of (14,6,17), FAIL at the other 12". At m17 the same shape `(10,6,7)` is "ok at 2, FAIL at 2 -- the SAME shape at different positions" (L435).
2. The face-C exception at its matched cell (L452-462): real 10 of 14 against family 30.0%; "it has no separability mechanism behind it" (L462).
3. The shared number is constant across hard runs at m17 (3) and m19 (4) (L215), and `sigma` is constant 0.600 at m17 and 0.667 at m19 (L173-174). No mechanism given for the constancy.
4. At m23 the association of `s` with C2 "runs the wrong way" (L216-218): "C2 succeeds at 0 of 2 when `s = 4`, 2 of 12 when `s = 5`, 4 of 4 when `s = 6` and 2 of 2 when `s = 7`". No mechanism given.
5. m23 "is the one machine where the top band is forced more often than the bottom" (L266-267; repeated L611 "m23 is the one machine where this reverses"). No mechanism given.
6. Gear 17 is in every minimum shared set of every hard run at m19 (16 of 16) while gear 19 is forced at 0 of 16 (L257). No mechanism given for gear 17.
7. Both m29 records have the same minimum shared set `{5, 13, 17, 19}` and both m31 records the same `{5, 7, 13, 17}` (L336-339); the resistant m29 run also has `{5, 7, 13, 17}` (L417). No mechanism given.
8. The two m31 hard runs that "pass the count and are still not separable" (L239-240). No reason given for those two.
9. Per-`v` glue rates at m23 follow the cheap/expensive letter split (L393-395): "`v=6`: 16 of 40, `v=7`: 6 of 88, `v=8`: 2 of 40 ... the ordering matches -- cheap letters glue, expensive letters do not"; then "`W` is above the family mean as often as below, so it cannot be the source" (L395-396).
10. "The run that no local certificate can prove is the run the next gear fuses into the record" (L360-361). Stated as an exact connection; no mechanism for why the resistant run and the record class coincide.
11. Family per-slack glue rates at m19 (L455-457): "0%, 0%, 0%, 10%, 27%, 0%, 0%, **29%**, 29%, 18%, 0%, 0%, 0% at slack 0..15, and the real machine sits at slack 9, one of the three highest". No mechanism for the slack profile.

### d. OWNER'S WORDS

none. The document quotes no instruction, idea or prediction of the human. (The phrase "following the clue" appears unattributed at L363 and L428.)

### e. CLOSINGS

1. Theory T, "Separability of the flanks as the cause of gluability" (D1, L657-660; verdict L622-626 "The branch's theory T is DEAD"). Class (i): "Refuting instance: m19, all 16 hard attaining runs have `s = 4` and C2 succeeds at 10." The verdict also words the reason as a count: "for a counting reason no machine below `{5..109}` can escape (`sum 2/g < 2`)" (L22, L598-599).
2. D2, "The graded quantity `sigma = s/u` as a discriminator" (L661-663). Class (i): "It tracks `s` exactly ... real percentiles 10.8 and 21.7 against 11.5 and 22.2."
3. D3, "The shared gears are the movable ones" (L664-665). Class (i): "Refuting instance: m29 `(18,10,30)`, shared set `{5,7,13,17}` with classes pad, stuck, stuck, stuck."
4. D4, "The one-third separation as a sharing-minimiser" (L666-669). Class (i): "Refuting instance: m23, gear 23, `D = 8` of `1..11`, `P(both) = 0.817` against a mean of 0.722 over separations."
5. D5, "The record's three top gears as its shared gears" (L670-671). Class (i): "Refuted at 10 of 10; they are its FREE gears."
6. D6, "A bounded-loss glue lemma restricted to the real teeth" (L672-674). Class (i): "Refuting instance: m29 `(18,10,30)`, GLUE-c loss 8, SEP-c loss 17." Also closed as useless by the chain-budget argument (L420-424): "**A bounded-loss glue lemma is both false and useless.**"
7. D7, "`W(v)` (the move cost of the letter set) as the cause" (L675-676). Class (i): "Above the family mean at `v = 7, 8, 9, 12, 13` and below at `v = 6, 10, 11`; no consistent direction."
8. Separability as a which-residues quantity (L246-248, L488-491, L526-527). Class (iv): "It is a face-A obstruction, not a face-C one"; "**Separability is not a which-residues property at this size; it is a capacity property.**"; "So the quantity is a face-A object, not a face-C one -- which is why it cannot carry the exception it was opened to explain."
9. Separability on the trivial runs (L179-180). Class (ii), by citation: "Separability lives entirely on the trivial runs, which the peel bound already discharges." (peel bound cited at L75-76 as alignment-rules 736-790.)
10. The "different arcs" picture of the one-third separation (L288-290, L503-505). Class (i): "at m29/m31 the top gear (29, 31) is smaller than `L+v+R` (about 55) at every extremal run, so every gear wraps and the 'different arcs' picture does not apply at all."
11. The forward object handed out of the branch (L614-618). Class (iv): "**how many gears carry no sharing obligation**, which is a question about how many gears strike a flank of length `F` at most once -- a counting question about the gear set, i.e. the wall's open thin place 1 (count gears, not columns), not this branch."
12. The wider family sweep (L465-467). Dropped with a stated reason (not class v): "A wider sweep (1500-3000 members) was attempted and abandoned on the lane's compute budget".
13. Stop-rule closings by citation, class (ii) as written (L124-125 rule; uses at L374-375 "2g.i.a's D5, cited, not re-derived", L509-510 "both cited from 2g.i.a, not re-derived", L589-590 "the peel bound, cited, not re-derived").
14. Node status (L632): "**Status of the node:** DEAD as a route. FACT for X1-X10 and for the divisor form of the letter set".
15. Scorecard closings P2-P9 (L646-653), each class (i) with counts: P2 "`s = 0` at 0 of 106"; P3 "family `s = 0` at 0 of 2832 hard runs ... 11.5th and 22.2nd percentile"; P4 "`s` is constant (3, 4) across all hard runs at m17 and m19 while C2 varies"; P5 "0 of 106"; P6 "gear 5 or 7 forced at 106 of 106, the top gear forced at 0 of 16 (m19) and 2 of 44 (m31)"; P7 "at or above the mean at 256 of 256"; P8 "the top gear is absent from the minimum shared set at 10 of 10"; P9 "max GLUE-c loss 1, 4, 5, 18, 24". P1 "HELD but vacuous" (L645).

### f. LOOSE ENDS

1. "The object to take forward is therefore not the flank pair but **how many gears carry no sharing obligation**" (L614-618). Pointed at "the wall's open thin place 1"; not picked up in this document.
2. The divisor form "is worth carrying: it says which gears the chain law makes movable, in closed form, for the real teeth only" (L633-634); "both point at the wall's thin place 1" (L635-637). Not picked up in this document.
3. Face C's exception "is not refuted -- the real machine is still above its matched family cell at both machines" (L460-461); survives "at about a factor 2.4 on seven independent mirror classes" (L631) with no mechanism.
4. The wider sweep (1500-3000 members) "attempted and abandoned"; "the cell rate is therefore known to about +-10 points" (L465-467).
5. The matched-cell table has rows for m17 and m19 only (L446-450); m23's five shapes are listed (L437) with no matched family cell.
6. The crossing point: the counting floor holds "for every machine up to `{5..107}`" and "`S` first exceeds 2 at **y = 109**" (L480-482). The document states nothing about machines at or above `{5..109}`.
7. The two m31 hard runs that pass the count and are not separable (L239-240): no follow-up.
8. The m23 reversal of the band split (L266-267, L611): no follow-up.
9. "the band the move lemma can move when `3v +- 1` is prime" (L613-614) and the match of per-`v` glue rates to the prime/composite split of `3v +- 1` (L393-395, L545-548): no follow-up.
10. Why the single shape glues at m19 and m23 and the other shapes fail (L436-437): no follow-up.
11. The teeth sweep and the arc-condition check cover m13..m23 only (L277, L292-313); the family was scored at m13, m17, m19 only (L184-187).

### g. CONSTRUCTION ARGUMENTS

1. Teeth ratio (L39-43): "Because `3 d_g = 6 u_g = 1 (mod g)`, the real separation satisfies `3 d_g = 1 (mod g)` at EVERY gear ... **the real teeth divide every gear's period in the ratio 1 : 2.**" Stopped: complete as stated (L43).
2. Separation certificate (L60-65): by CRT pick `z`; "`z+L` is an opening (it is `x_1` modulo every left gear and `x_2` modulo every right gear, both openings)"; "So **separability implies the glue**". Stopped at L218-219: "is vacuous where it matters, because `s = 0` never happens on a hard run."
3. Graded certificate (L66-70): "The same CRT point certifies `F_2(M) >= a + b + 2`." Stopped at L413-414: "**The loss is not bounded: it grows with the machine**".
4. Minimal covers (L152-154): "shrinking a cover can only shrink the intersection, so the minimum is attained at a pair of minimal covers". Stopped: complete as stated.
5. Counting floor (L240-248, L473-484): "covering a flank of length `n` needs gears of total capacity `sum 2/g >= 1`, and covering both flanks from disjoint sets needs 2, while the machine's whole capacity is ... always below 2 and rising only like `log log y`. So separability of two long flanks is impossible in every machine of this size, real or counterfactual." Uses "Gear `g` strikes about `2n/g` of the `n` columns of a flank" (L474). Stopped at L480-481: "`S` first exceeds 2 at **y = 109** ... for every machine up to `{5..107}`".
6. Capacity pins separability (L488-491): "Its value is pinned by `S(M)`, which is the same for every member of the family. That is why the real machine sits at the 11th-22nd percentile in it and not in the tail: there is nothing for the teeth to be atypical about." Stopped there.
7. Arc window (L284-290): "When the whole run fits in one gear period (`L+v+R-1 <= g`) the two arcs are disjoint and this says: one tooth in each arc, so the separation must lie in the window `W` ... a gear with `D < v+2` and `g-D > L+v+R-2` can never strike both." Stopped at L286-290: "**That exemption is empty for the real machine on record-class runs**"; "every gear wraps and the 'different arcs' picture does not apply at all."
8. Wide teeth (L318-321, L499-502): "the admissible separations are `1..(g-1)/2`, the real one is `(g +- 1)/3`, so the real teeth sit at two thirds of the way to the widest possible separation, and wide teeth are MORE likely to put one tooth in each flank." Stopped at L321-322: "Item 3's hypothesis is refuted in the opposite direction."
9. Top gears free (L493-498): "The top gears strike a flank once or twice and are free. So the two flanks separate at the top and are welded at the bottom ... the record's gluing gears are free of sharing precisely because they are too big to be needed twice." Stopped at L614-618, handed to "the wall's open thin place 1 ... not this branch".
10. Record pieces short then long (L353-355): "**A record's pieces are separable while they are short and become inseparable exactly when they become long** -- the counting floor again." Stopped there.
11. Why gluability is not separability (L507-512): "the glue never asks the left flank to be blocked by left gears. Offset `j` below the hole is covered by a left gear through the column `x_0+1+j` OR by a right gear through the column `x_0+1+j+v`, which is a different column." Stopped at L509-512: "Its content is one column (the shadow lemma) and its currency is the move lemma -- both cited from 2g.i.a, not re-derived."
12. Letter gears as divisors (L365-367): "`3 d_g = 6 u_g = 1 (mod g)`, so `v = +- d_g (mod g)` iff `3v = -+ 1 (mod g)`". Stopped: complete (X8, L585-586).
13. Family letter gears small (L373-374): "A random member has `v` as a letter of `g` with probability about `2/g`, so its letter gears are typically SMALL." Stopped at L374-375: "Same expected count ... different size distribution."
14. Bounded-loss lemma buys nothing (L420-424): "a certificate of loss `c` gives `N(v) <= F_2 + c` and hence `Q*_3 <= F_2 + c + b`, so the chain budget needs `F_2 + c - F <= a` ... Any `c > 0` makes two more rungs fail." Stopped at L423-424.

---

## Document 2: research/proof/separation_drives_K.md (lines 1-691, whole file)

Header: "Branch R2.a.i.a.1.a.i - IS THE REAL SEPARATION WHAT DRIVES K(d)?" (L1). Parent node R2.a.i.a.1.a (L3). "Weak point **W3** of `research/proof/the_wall.md`, with W1 and W2 in view" (L3-4).

### a. OBJECTS

1. Islands and gears (L26-27): "Islands of `[1, d)`: offsets `i` with `1 <= i < d` and `i mod 35 in {5, 10, 12, 17}`; `m = m(d)` their number. A **gear** is a prime `g > 7`."
2. The parent's real gear (L29-32): "classes `(2 - r) u_g` and `(-r) u_g` mod `g`, with `u_g = 6^{-1} (mod g)` and `r = q^2 mod g` any nonzero quadratic residue. The two classes sit at separation `s_g = 2 u_g = 3^{-1} (mod g)` and the phase `a_g = -r u_g` runs over the coset `-u_g * QR(g)`, of size `(g-1)/2`."
3. The family parameterisation (L32-36): "obtained by replacing `u_g = 6^{-1}` with an arbitrary nonzero `u_g` mod `g`, changing nothing else".
4. The four families (L38-43): real (`u_g = 6^{-1}`), coherent(c, r) (`s_g = c r^{-1}`, "the same rational `c/r` at every gear"), random (`u_g` uniform on `1..g-1`, independent per gear), free ("the gear picks any two classes (parent's `K_free`)").
5. `K_X(d)` (L45-46): "the least number of gears of family `X`, each used once at one reachable phase, whose strikes cover every island of `[1, d)`."
6. Gear pool (L48): "gears `11 <= g <= 3d + 2`, plus one generic singleton per island."
7. Pair-capable gear (L116-117): "it can strike two islands of `[1, d)`".
8. The four-point shape and its diagonal (L304-309; L122-124): "`x, x + S_g, x + S_h, x + S_g + S_h (mod gh)`, `S_g = CRT(s_g mod g, 0 mod h)`, `S_h = CRT(0 mod g, s_h mod h)`", `x = CRT(a_g, a_h)` free.
9. `N(y)` (L313): "`#{ i in [1, d) : i = y (mod gh), i mod 35 in {5, 10, 12, 17} }`".
10. `n_g(i)` (L335-337): the number of reachable phases of gear `g` striking island `i`, "`n_g(i) in {0,1,2}` (`n_g(i) = 2 chi_g(i)`, the parent's doubling law)".
11. Reachable-phase correlation (L338): "`C(g,h) = (1/m) sum_i n_g(i) n_h(i)`, which is 1 under no correlation".
12. Tail gear and tooth distances (L378-379): "A gear `g > d` ... its tooth distances `{s_g, g - s_g}`"; `delta` the smaller tooth distance.
13. `T`, `T_crt`, `E` (L425-426): "`T` is the total pairwise overlap `sum_{j<k} |S_j ∩ S_k|`, `T_crt = sum_{j<k} 4m/(g_j g_k)` the CRT-independent value for the same gear set, `E = sum_i (mult_i - 1)` the wasted strikes."
14. Budget (L133, L507): "the budget `sum |S_j| / m`"; "`B = sum_j max_phase |S_j|` is the budget of the `K` cheapest gears".
15. `Kneed(d)` (L456): "`K(d) > pi(sqrt(6 d)) - 3 =: Kneed(d)`".
16. The frontier (L479-481): "For the gear set `11 .. p_Kneed`, one reachable phase per gear, HiGHS-certified **maximum coverage**".
17. (S-W3) (L509-511): "For every `Kneed = pi(sqrt(6d)) - 3` gears above 7, each used once at the fixed separation `2 x 6^{-1} (mod g)` and any reachable phase, the strikes wasted on already-struck islands exceed the budget surplus: `sum_i (mult_i - 1) > sum_j |S_j| - m`."
18. (S-W3-pair) and `X` (L515-516): "any two of those gears strike at least `X` islands of `[1, d)` in common, with `X > (max mult / 2) * 2 (B - m) / (K (K - 1))`."
19. W1 / W2 (L12-14): W1 "prove the overlap bound for the one-third separation specifically"; W2 "the constant to prove is the family's".

### b. EXACT LAWS

1. `K_real(d) = 6, 9, 14, 17, 20, 22` at `d = 140, 280, 560, 840, 1120, 1330` (L217-218). Status: "each HiGHS-certified optimal"; "**239 ILP rows, every one HiGHS-certified optimal** ... 0 rows returned as a bound only" (L203-204, L576).
2. `K_free = 4, 6, 9` at `d = 140, 280, 560` (L218-219). Status: certified, matches the parent.
3. N-S5 (L226-231, L574): "`K_real(d)` is exactly the **mode** of the distribution of `K` over 30-40 independent random separations, and its mid-rank percentile is **0.500, 0.463, 0.750, 0.483, 0.500** at `d = 140, 280, 560, 840, 1120` (and 0.625 on the four draws affordable at `d = 1330`)". Status: measured, 6 arcs, 189 random draws, 0 exceptions.
4. Random spread (L235, L575): "The full spread is **2, 2, 1, 2, 2, 1** gears at the six arcs". Status: measured, 0 exceptions to "at most 2".
5. Pool robustness (L196-199, L240-242): pool `11 .. 12d+2` at `d = 280`: random `{8:1, 9:25, 10:4}`, `K_real` "unchanged at 9 (as it must be, the bound being proved)", percentile 0.450 against 0.463. Status: measured, one arc, 30 random.
6. Pool completeness for the real separation (L49-50): "a gear covers a pair `{i, j}` only if `g | 3(i-j) -+ 1`, so only if `g <= 3d`". Status: stated as fact (r41's complete play list, L193-194).
7. Coherent families `r = 3, 5, 7` (L248-250, L601-602): "`K = 5..6, 8..9, 13..14, 17, 20` - **identical to real and to the random mode at every arc**, and at `d = 1120` all five families (real, 1/5, 2/5, 2/7, 4/7) return exactly 20." Status: measured (table L210-214).
8. Missing-gear control (L255-262, L579): "Every `r = 11, 13` family lands **at or below** its own missing-gear baseline." Status: measured, 3 arcs x 4 families, 0 of 12 exceptions.
9. N-S1, mean-overlap identity (L322-330, L567): "For any two gears `g != h` and **any** separations `s_g, s_h`, the mean of `|S_g ∩ S_h ∩ Islands(d)|` over all `g h` phase pairs is exactly `4 m / (g h)`." Status: "Proof in one line"; "**72 checks, 0 exceptions**".
10. Reachable-phase mean overlap (L337): "`(4 / ((g-1)(h-1))) sum_i n_g(i) n_h(i)`". Status: stated formula.
11. `C(g,h)` over 861 pairs of gears `11..199` (L341-349): real 0.9755, 0.9534, 0.9740; percentile of real 0.833, 0.367, 0.967 at `d = 280, 560, 1120`. Status: measured, 30 random draws; "no consistent sign".
12. N-S2, coherence closed under CRT (L353-360, L568): "`r (S_g + S_h) = c (mod g h)`"; proved in two lines; "**every pair of gears `11..499` (4,095 pairs) for eight rationals: 32,490 checks, 0 exceptions**".
13. N-S3, the machine's diagonal is never short (L364-370, L569): "`min(S_g + S_h, gh - (S_g + S_h)) = (gh ± 1)/3` at every pair ... the measured minimum of `|diag| / gh` over all 4,095 pairs is **0.331551**, 0 exceptions. Hence for `gh > 3d` the two *diagonal* strikes of a pair of real gears can never both land in `[1, d)`." Random: diagonal below `d = 1120` on 0.165, 0.170, 0.165 of pairs; real 0.067 (273 of 4,095, "every one of those has `gh < 3d`").
14. Real smaller tooth distance (L384-386, L570): "the smaller tooth distance is `(g ± 1)/3` at every gear"; "so no gear above `3d` can take an island pair | every gear in `(d, 4d]` at 6 arcs | **0**".
15. Island-difference filter (L380-382): "the distance must be an island difference mod 35 (i.e. in `{0, 2, 5, 7, 12, 23, 28, 30, 33}`, 9 of 35 residues), and the number of island pairs at a distance `delta` falls off linearly in `delta`." Status: stated.
16. N-S4 (L398-404, L571-572): tail tooth distance "at **0.688-0.697 of the arc** at every one of the six arcs, against 0.496-0.503 for a random separation - **outside the entire random range at all six arcs (180 draws, 0 exceptions)**"; island pairs reached 0.42, 1.40, 2.19, 2.95, 3.92, 5.26 against random means 1.10, 1.93, 3.79, 5.62, 7.92, 9.32, "below the whole random range at 5 of the 6 arcs".
17. Pair-capability by band (L409-416, L573): real below every random draw in `(1.5d, 3d)`; "3 arcs x 10 draws | **0** of 30". Fractions: "real 0.14-0.34 and random 0.15-0.45" (L161).
18. Budget at the optimum (L271-282): real below the random median at four of five arcs (1.062 vs 1.125, 1.156 vs 1.203, 1.167 vs 1.240, 1.227 vs 1.266), above at `d = 140` (1.188 vs 1.062). Status: measured.
19. Optimal real gear sets (L284-294): "the compulsory prefix `11..31` present from `d = 385` on, then a tail", sets listed for the six arcs. Status: reported from the ILP.
20. Anatomy (L428-443): real `T/T_crt` 0.300 at `d = 280` (random 0.380-0.924), 0.400 at `d = 560` (random 0.396-0.717). Status: measured, one optimal cover per family, 8 random draws; "confounded" (L444).
21. Requirement against the ladder (L463-473, L577): `Kneed` = 6, 9, 13, 16, 19, 21; margin `K - Kneed` = 0, 0, +1, +1, +1, +1; "`K_real(d) > pi(sqrt(6d)) - 3` | `d = 560, 840, 1120, 1330` | **0** (it FAILS, with equality, at `d = 140` and `d = 280`)". The `c` with `K = pi(sqrt(c d)) - 3`: 3.78, 4.89, 6.22, 6.00, 6.15, 7.07 (L469).
22. N-S7 frontier (L483-490, L578, L624-626): the `pi(sqrt(6d)) - 3` cheapest gears "leave **0, 2, 3, 3, 4, 4** islands open at `d = 140, 280, 560, 840, 1120, 1330`". Status: HiGHS-certified maximum coverage. Random separations on the same sets leave "0-2, 0-1, 2-3, 2-4, 3-4 and 3-4" (L492).
23. Cover identities (L501-504): "`m = |union S_j| = sum_j |S_j| - E`", "`T = sum_i C(mult_i, 2)`", "`E >= 2 T / max_i mult_i`". Status: stated identities.
24. Constants on the frontier sets (L521-526): `X` needed 0.200, 0.194, 0.244, 0.275, 0.298, 0.314; CRT-independent mean 0.222, 0.300, 0.401, 0.469, 0.505, 0.527; ratio 0.90, 0.65, 0.61, 0.59, 0.59, 0.60; adversary `T/T_crt` 1.21, 0.74, 0.67, 0.55, 0.57, 0.54. Status: computed exactly.
25. Maximum multiplicity on the frontier (L485-490, L536): 3, 3, 3, 3, 4, 4.

### c. UNEXPLAINED REGULARITIES

1. The margin `K - Kneed` is exactly +1 at every arc `d = 560 .. 1330` and exactly 0 at `d = 140, 280` (L468, L471-475): "the margin is exactly one gear at every arc where it holds". No mechanism given for the exact value.
2. The tightness of the random distribution (L233-235): "36 of 40 draws give the same value as the real machine at `d = 140`, 33 of 40 at `d = 280`, 27 of 30 at `d = 840`, 33 of 35 at `d = 1120`, 3 of 4 at `d = 1330`". No mechanism for why `K` is nearly constant across separations beyond "the one-phase rule drives `K`" (L640).
3. The flat ratio (L530, L541-543): "The ratio the proof needs settles at about 0.59-0.60"; "the object is the ratio, and the ratio is flat." No mechanism given.
4. The adversary's `T / T_crt` on the frontier sets settles at 0.55, 0.57, 0.54 (L526). No mechanism given.
5. The real optimum has "the **lowest** `T/T_crt` of the comparison at both arcs" (L441-445); "Filed, not claimed" (L633). No mechanism; flagged "confounded".
6. The real budget ratio is below the random median at four of five arcs (L279-282): "slightly *tidier*". No mechanism.
7. Real `C(g,h)` is below 1 at all three arcs (0.9755, 0.9534, 0.9740) and the random medians are 0.9599, 0.9585, 0.9632 (L343-345), where "1 under no correlation" (L338). No mechanism for the common deficit below 1.
8. Islands left open by the cheapest `Kneed` gears: 0, 2, 3, 3, 4, 4 (L485-490). No mechanism for the values.
9. `coh:1/5` returns one gear fewer than real at `d = 140, 280, 560` (5, 8, 13 against 6, 9, 14; L210-212). Reported as within the random spread; no mechanism.
10. At `d = 1120` real, 1/5, 2/5, 2/7, 4/7 all return exactly 20 (L250, L602).

### d. OWNER'S WORDS

none quoted. The document refers to "the brief" without attribution to the human: "the form the brief asks for" (L513) and "The brief's rule: `K_real` above the 80th percentile of the random distribution at every `d` means W1 ...; `K_real` typical means W2" (L547-549). What happened: "**The verdict is W2.**" (L553).

### e. CLOSINGS

1. "The real one-third separation drives `K`." (L668-671). Class (i): "Refuted at six arcs with 189 random draws: `K_real` is the mode of the random distribution every time, percentile never above 0.75. Do not re-open the question of whether the machine's teeth are special *for the adversarial cover number*."
2. W1 closed in favour of W2 (L551-553, L640): class (i), same data: "mid-rank percentile 0.500, 0.463, 0.750, 0.483, 0.500 - never above 0.80, never below 0.46. **The verdict is W2.**"
3. "Coherence (the same rational at every gear) raises the pairwise overlap." (L672-675). Class (ii) for the mean ("a one-line identity, so no separation can move it", N-S1 L322-328) and class (i) for the reachable-phase version ("percentile 0.83, 0.37, 0.97 at `d = 280, 560, 1120` - no consistent sign, 5% spread").
4. "The real separation makes the optimal cover wastier." (L676-678). Class (i): "its budget ratio is below the random median at four of five arcs and its optimum's total pairwise overlap is the *lowest* in the comparison."
5. "A coherent family with denominator `r` equal to a gear." (L679-682). Class (i), by the control table L255-259; also a label: "the parent's N-C5, not a separation effect".
6. "The pairwise-overlap lower bound as a route to `K(d) > pi(sqrt(6d)) - 3`, via `E >= 2T/max mult`." (L683-687). Class (i): "The conversion loses `max mult / 2`, measured at 1.5-2.0, and the rigorous requirement then exceeds the CRT-independent pairwise mean itself"; "**A pairwise-overlap lower bound cannot close the root statement through this conversion.**" (L539).
7. "`P5c` as stated" (L688-691). Class (i): "false by a factor of five, because a tooth distance must also be an island difference mod 35 (9 of 35 residues)."
8. Prior art (L591-593). Class (iii): "**Prior art, named once and stopped.** The four-point CRT shape of two gears' joint strike set and the `4m/(gh)` mean are the Chinese Remainder Theorem; the free-separation row is the project's own `jk-family` restatement of the two-class Jacobsthal function. Neither is developed here."
9. Pre-registered stop rule (L59-63). Class (iii)/(iv) as a rule: "A fitted curve, a density, or a restatement of the doubling law, of N-R5 (large gears strike islands at `2/g`), or of the counting requirement is **not** a finding. Any sub-question that reduces to CRT, to Mertens, to the Erdos-Rankin construction or to the Jacobsthal function `j_2 = h_2` is named in one line as classical and stopped."
10. A constant pairwise-overlap statement (L541-543). Class (i): "`X` and the CRT mean both **grow** with `d` (0.20 -> 0.31 and 0.22 -> 0.53), so no *constant* pairwise overlap statement is the right object at all".
11. Prior closing recalled (L8-10): "Branch 6 asked the same question of `F` ... found the real one-third spacing at the 14th-22nd percentile of random symmetric spacings, and closed as DEAD *as a driver of F*." Class (i) as reported here.
12. The real optimum's low `T/T_crt` (L441-445, L633-636). Set aside with a stated reason: "it is confounded (the covers being compared have different `K` and different gear sets)"; "Filed, not claimed".
13. P7's "6 of 6" (L471-472). Class (i): "fails, with equality, at the two smallest arcs (4 of 6; P7's '6 of 6' is refuted)".
14. The machine's coherence as a lever on `K` (L555-558). Closed as below resolution: "It makes it **invisible to `K`**: the tail gears carry 3-7 of the 20 gears of an optimal cover and about two islands each, so halving their reach is worth a fraction of one gear, below the resolution of `K`."

### f. LOOSE ENDS

1. "The live object is a lower bound on the wasted strikes `E` directly." (L540; repeated L686-687 "not on `T`"). Not picked up in this document.
2. (S-W3) is stated (L509-511) and not proved or tested beyond the frontier table.
3. "the target statement is about the **family** ... and the constant to prove is the family's constant, not the machine's" (L657-659). Left as the statement to prove.
4. "the object is the ratio, and the ratio is flat" (L542-543). No follow-up.
5. "Any future family comparison must use `r` outside the gear range or delete the same gear from every family." (L681-682).
6. The requirement "fails, with equality, at the two smallest arcs" (L471); nothing later says what that does to the window statement at those arcs.
7. Coverage gaps in the tables: 4 random draws at `d = 1330` (L177, L229 "the four draws affordable"); no coherent families at `d = 1330` and only four at `d = 1120` (L214-215); `K_free` only at `d = 140, 280, 560` (L213-215); anatomy at `d = 280, 560` only (L424); pairwise overlap at `d = 280, 560, 1120` only (L181).
8. The low `T/T_crt` and low budget ratio of the real optimum: "two more measurements in which the real teeth are *better* than random for the adversary, not worse" (L633-636). Filed, not followed.
9. N-S2, N-S3, N-S4 "act in the direction that *hurts* the adversary" (L555-556) and act "where `K` cannot see them" (L653-654). No object is named in which they could be seen.
10. "Whatever the separation does, it does through the reachable-phase restriction or through the minimum." (L332-333). The minimum over reachable phases (P5b, L109-113) was answered with the correlation `C` (L160); the fraction of gear pairs achieving overlap 0, the quantity P5b names, is not reported.

### g. CONSTRUCTION ARGUMENTS

1. Pool completeness (L49-50): "a gear covers a pair `{i, j}` only if `g | 3(i-j) -+ 1`, so only if `g <= 3d`; a singleton is available at infinitely many gears above that". Stopped: complete as stated.
2. Restriction direction (L51-52): "a large gear whose random `s_g` happens to land below `d` can pair two islands - and a restriction can only *raise* `K`". Stopped at L242: "The pool restriction is not what makes the real machine look ordinary."
3. Mean overlap (L326-328): "island `i` lies in exactly two of the `g` classes of gear `g` (`a_g = i` and `a_g = i - s_g`) and in exactly two of the `h` classes of gear `h`, so it is counted in exactly four of the `gh` phase pairs; summing over islands gives `4m`, whatever the separations are." Stopped at L332-333: "So a 'coherence raises the overlap' mechanism cannot exist at the level of the mean. Whatever the separation does, it does through the reachable-phase restriction or through the minimum."
4. Rigid shape (L316-318): "**Only the shape `{0, S_g, S_h, S_g + S_h}` depends on the separations**; the two phases move the whole shape rigidly." Stopped at L317-318 (split into mean and shape).
5. Pair-capability threshold (L115-117): "`3 s_g = 1 (mod g)` forces `s_g = (g+1)/3` or `(2g+1)/3`, so `min(s_g, g - s_g) = (g +- 1)/3` for **every** gear. Hence every gear `g < 3d` is **pair-capable** ... and no gear above `3d` is - a sharp threshold." Stopped at L416-418: "ignored the mod-35 filter and is wrong by a factor of five"; surviving half L690-691: "no gear *above* `3d` is pair-capable for the real separation".
6. CRT closure and the diagonal (L355-357, L365-367): "`S_g + S_h` is `s_g` mod `g` and `s_h` mod `h`, so `r(S_g + S_h)` is `c` mod `g` and mod `h`, hence mod `gh`"; "so it is never below `gh/3` ... Hence for `gh > 3d` the two *diagonal* strikes of a pair of real gears can never both land in `[1, d)`." Stopped at L372-374: "it acts on the **tail gears**, and it acts against the adversary. Section 2 shows it does not move `K`."
7. Tail gears (L378-382, L401-403): "A gear `g > d` covers at most two islands, and two only if the two islands differ by exactly one of its tooth distances"; "Because the number of island pairs at a given distance falls linearly in that distance, the real tail gear reaches about **half** as many island pairs as a random one". Stopped at L556-558: "the tail gears carry 3-7 of the 20 gears of an optimal cover and about two islands each, so halving their reach is worth a fraction of one gear, below the resolution of `K`."
8. Coherent family losing a gear (L251-252): "the rational `c/r` **has no value at the gear `g = r`**, so those families simply lose gear 11 or gear 13." Stopped at L261-262: "The whole excess is the lost gear."
9. Wasted strikes (L506-507, L513): "**no `K` gears can cover if `E > B - m` at every phase choice**"; pairwise form "follows from `E >= 2T / max mult`". Stopped at L535-540: "The elementary conversion from pairwise overlap to wasted strikes is lossy by `max mult / 2`, and the loss is fatal ... That asks the adversary to be unable to reach even independence, and it beats independence by a factor 1.75."
10. The requirement (L453-460): "The window statement follows from `K(W(q)) > pi(q) - 3` with `W ~ q^2/6`, i.e. `K(d) > pi(sqrt(6 d)) - 3`"; "the constant `c` must exceed **6**". Stopped at L471-475: "met from `d = 560` on and fails, with equality, at the two smallest arcs ... true with no room to spare".
11. Cheapest gears (L479-480): "The requirement asks that **no** `Kneed` gears cover. The cheapest `Kneed` gears have the largest budget, so they are the natural place to look." Stopped at L492-494: "Same answer as section 2, from a different instrument."
12. What buys the growth of `K` (L558-561): "bought by the one-phase-per-gear rule (the parent's factor: 20 against 12 at `d = 1120`) and by *having* a fixed separation at all (the parent's factor 1.5 against `K_free`), and by nothing about **which** separation it is." Stopped there.
13. Pre-registered mirror argument (L76-77): "a *short* record and a *large* cover number are the same statement, 'these teeth cover badly'". Stopped at L153: "**REFUTED**".

---

## Document 3: research/proof/shelves_cofactors_2026-09-23.md (lines 1-389, whole file)

Header: "Round record: acting, missed copies, shelves, survivor classes and gear pairs" (L1). "Every statement below comes from the six adjudicated angles. I re-ran the load-bearing ones as bounded foreground scripts, rebuilt from raw divisibility, and state the ranges I re-checked." (L3). Closing note: "Nothing under C:/dev/primes was modified." (L382); scripts listed in a temp scratchpad (L384-389).

### a. OBJECTS

1. Copy `j` with legs `(30j−1, 30j+1)`: used throughout, not defined in one place; seen at L8 ("g² ≤ 30j+1"), L80 ("Copy 1 = (29, 31)"), L171 ("(30j−1)(30j+1)").
2. Acting (A1, L8): "Gear g acts on copy j iff g² ≤ 30j+1. Writing the struck leg as g·h, this is exactly h ≥ g."
3. Revealed copy (L80, L153): "Gear 5 acts there but strikes nothing, so copy 1 is revealed"; "revealed ⇔ both legs prime".
4. Shadowed strike (A3, L12): "Every strike that does not act is shadowed. The least prime factor of that leg acts on the same copy."
5. Below-square strike (A4, L14): a strike of gear g below its own square.
6. The missed copy `c_g` (B1, L24, L27): "the lowest copy at or above height g² that g does not strike"; "c_g is copy J_g = ⌈(g²+1)/30⌉". Case 1 / case 19 by `g² mod 30` (L25-26, L264).
7. Inert gear (B5, L37): "A gear h is inert when it can never strike c_g for any prime g > h of the given case."
8. Excluded classes `E_h` and local factor `w_h` (B8 L48; L274): "w_h = 1 − |E_h|/(h−1)".
9. `t_g`, `x_g` (B9, L50-52): "t_g = 15⁻¹ mod g"; `x_g ≡ −1` (case 1), `x_g ≡ −2·5⁻¹` (case 19).
10. `p1`, `p2`, the n-th missed copy (B10 L56; L281 "p1, the length of the silent run headed by c_g"; L295).
11. Protection from above (B11, L62): "No gear larger than g acts on J+M".
12. Shelf (C1, L75-77): "shelf(g) = [j_g, j_g'), where j_g = ⌈(g²−1)/30⌉ = ⌊(g²+11)/30⌋ = (g²−1+12χ(g))/30, with χ(g) = [g² ≡ 19 mod 30]."
13. Shelf size `N(g)` and gap `G = g'−g` (C2, L83).
14. Own-shelf silence and `off(r)` (C4, L89; table L305): "g strikes no copy of its own shelf".
15. Deferral (C8, L113): "For a silent gear, the first acting strike lands on the shelf of the largest prime in (g, g + off/2 − 1]."
16. `R_i`, `S_i`, `V(p)` (C11, L121): "R_i = S_i ∩ V(p_i), where V(p) is the survivor set of machine p."
17. `M_i` (C13, L125): "the least machine that reveals shelf i".
18. Cofactors (D1-D3, L128-135): "Strikes of gear g are in bijection with cofactors h ≡ ±u mod 30, where u = g⁻¹ mod 30"; "k0 = min(u, 30−u) ∈ {1, 7, 11, 13}"; "j0 = (g·k0 − ε)/30"; "a_g = −ε·j0 mod g".
19. `σ_g` (D5, L149): "σ_g = min(t_g, g − t_g)".
20. `T` (D6, L152): "a composite has a prime factor at or below its square root".
21. Variant machines M210, M2310, SKEW (D6, L154-159).
22. Survivor classes `S_q` (E1, L162): "S_q = ∏_{7≤g≤q} (Z/g ∖ {±a_g}) mod M_q = q#/30. Equivalently S_q = {j : gcd(900j²−1, M_q) = 1}".
23. Affine stabiliser of `S_q` (E2, L165).
24. `P(j)` (E3, L171): "the least prime factor of (30j−1)(30j+1)".
25. Thresholds `A_up`, `A_lo` and the blind count `blind_x` (E4-E5, L174-179).
26. Gear pair `p < q = p + d`, same-leg and split joint copies, `w` (F1, L188-191); least split copy and `c` "defined by d·h_p = c·q ± 2" (F3, L195).
27. First-strike copy (F5, L201): "J_g = min{j ≥ 1 : g | 30j ± 1} = min(a_g, g − a_g)". (The symbol `J_g` is also used at L27 for `⌈(g²+1)/30⌉`.)
28. Twin classes A, B, C and Type-C twins, `j* = (p+1)/30` (F7 L215-217; L338-340).
29. Total blame map (L233): "b(j) = lpf(30j−1)".
30. Crossover gaps (L313).

### b. EXACT LAWS

Statuses are as written: "Re-checked" ranges are the assembler's own re-runs (L3).

1. A1 (L8): acting iff `h ≥ g`. "It is a per-integer identity."
2. A2 (L10): "For j ≥ 1: no acting gear strikes j iff both legs are prime." Proof given. "Copy 0 is the single exception".
3. A3 (L12): every non-acting strike is shadowed.
4. A4 (L14-21): "Gears 7 and 11 are the only gears with no strike below their own square. The number of below-square strikes of gear g is exactly 2⌊g/30⌋ + c(r)". Re-checked: all gears ≤ 2000, raw; 1043 below-square strikes (gears < 500, copies < 3000).
5. B1 (L24-29): location and legs of `c_g`. "Re-checked: all gears < 50000, both readings, raw."
6. B2 (L31): g divides neither leg of `c_g`. Argued.
7. B3 (L33): "No gear larger than g acts on c_g." Argued.
8. B4 (L35): "A gear h with 7 ≤ h < g strikes c_g iff g² ≡ −A or −B (mod h)"; "each h excludes 0, 2 or 4 classes of g mod h."
9. B5 (L37-40): inert-gear classification by `h mod 7`, `mod 120` (case 1), `mod 3`, `mod 40` (case 19). "Re-checked: residue form for all h ≤ 5000; raw with prime g < 10⁵ for the first 60 gears."
10. B6 (L42): "Gear 7 never strikes c_g in case 1. In case 19 it strikes c_g iff g ≡ ±2, ±3 mod 7. Re-checked for g < 200000."
11. B7 (L44-46): "c_g survives every smaller gear iff both legs of c_g are prime." Gears 7..199999: 233 case-1 gears and 95 case-19 gears; "The congruence count and the both-legs-prime count agree. Re-checked."
12. B8 (L48): "Only for each fixed finite H: ... relative density ∏ w_h ... This follows from CRT and Dirichlet."
13. B9 (L50-54): "g strikes copy J+M iff M ≡ x_g or x_g + t_g (mod g)"; "exactly g−2 of every g consecutive copies above the square are missed. Re-checked for gears < 30000; raw for gears < 3000."
14. B10 (L56-60): "p1 = 1, 2, 1 at g = 7, 11, 29, and p1 ≥ 3 for every other gear ... Proof: p1 ≤ 2 forces g ≤ 45. Re-checked for gears < 30000."
15. B11 (L62): "No gear larger than g acts on J+M iff M < (g'² − g² − B)/30, with B = 30 in case 1 and B = 12 in case 19. Re-checked for case 19, g < 20000."
16. B12 (L64-72): n-th missed copy, congruence count against both-legs-prime count, gears 7..199999: n=1 233/95 vs 233/95; n=2 513/157 vs 513/157; n=3 167/327 vs 167/326. "The single n=3 mismatch is at g = 17, with legs (359, 361) and 361 = 19²."
17. C1 (L75-81): shelves "tile the copies from j = 2 onward"; "Re-checked for gears < 2·10⁶."
18. C2 (L83-85): "N(g) = (G(2g+G) + 12(χ(g')−χ(g)))/30"; "the only shelves of size ≤ 2 are those of 7, 11 and 17, each of size 2" (gears whose next gear is ≤ 2·10⁶).
19. C3 (L87): "The acting set on every copy of shelf(g) is exactly the primes in [7, g]. Re-checked raw on copies 0..19999."
20. C4 (L89-101): own-shelf silence iff `g(g+off(r)) ≥ g'²`; classification by r (never silent for r = 1, 7, 11, 19, 29; r = 17 iff g+2 prime; r = 13 iff g+4 prime; r = 23 iff g+6 or g+8 prime). "It is a theorem." "Re-checked for gears ≤ 300000; below 30000 there are 3242 gears, 576 of them silent."
21. C5 (L103): "c_g = j_g in case 19 and c_g = j_g + 1 in case 1. c_g lies in shelf(g), and g strikes every copy from j_g up to c_g."
22. C6 (L105): "If g is silent, every composite leg on its shelf has least prime factor < g."
23. C7 (L107-111): own-shelf strike count for twins at the gear: 1 (r = 11), 2 (r = 29), 0 (r = 17). "Re-checked for gears ≤ 300000."
24. C8 (L113-115): deferral law, with argument; "Re-checked for gears ≤ 300000."
25. C9 (L117): step law, "isqrt(H) = g + δ/2 − 1 whenever (δ/2−1)² − e ≤ 2g and δ²/4 > e."
26. C10 (L119): "Runs of consecutive silent gears have length at most 2 ... 282 such runs below 300000 (re-checked)."
27. C11 (L121): "Every acting strike on shelf(p_i) comes from a gear ≤ p_i. So R_i = S_i ∩ V(p_i)".
28. C12 (L123): "No shelf contains a mirror pair (j, P−j) with P = p_i#/30, since every shelf element is below P/2."
29. C13 (L125): `M_i` equals "the maximum, over the shelf's copies with a composite leg, of the least prime factor among those composite legs."
30. D1 (L128): strikes in bijection with cofactors `h ≡ ±u mod 30`.
31. D2 (L130-131): admissible cofactors `≡ ±k0 mod 30`; "(Z/30)*/{±1} is cyclic of order 4, generated by [7]"; over the first 2000 gears k0 = 1, 7, 11, 13 occur 488, 507, 497, 508 times (re-checked).
32. D3 (L133-137): struck copies `j = m·g ± j0`; "The gaps alternate g − 2j0 and 2j0"; "The first acting cofactor is g + off(r)". "Re-checked raw for gears ≤ 2000."
33. D4 (L139-140): first acting cofactor on each leg; "re-checked on the first 3000 gears"; "h_lo ≠ g in every row. This alone does not show that c_g is missed; that is proved by B1–B3."
34. D5 (L142-150): "15·t_g = k·g + 1" with k = 14, 2, 4, 8, 7, 11, 13, 1 by class; "15σ_g = k'g ± 1, with k' ∈ {1, 2, 4, 7}"; "(p−1)/15 ≤ σ_p ≤ (7p+1)/15". "Re-checked for gears ≤ 30000."
35. D6 (L152-159): "T implies: acting ⇔ h ≥ g, revealed ⇔ both legs prime, and below-square strikes are redundant." "T does not imply" the spoke set, the exception set {7, 11}, the mirror, the location of c_g, the silence constants; "each is refuted by a variant machine in which T holds".
36. E1 (L162-163): `|S_q| = ∏(g−2)`; "For q = 7, 11, 13, 17: 5, 45, 495, 7425 (re-checked)."
37. E2 (L165-168): "The affine stabiliser of S_q is exactly {j ↦ uj : u² ≡ 1 mod M_q} ≅ (Z/2)^r. Translations are excluded."; "∏(g−3) survivors lie in free orbits."
38. E3 (L170-172): "the reduction S_{q'} → S_q is onto and exactly (p−2)-to-1"; "For j ≥ 1, j ∈ S_q iff q < P(j)"; "The integer intersection of the whole tower is {0}."
39. E4 (L174): `A_up = ⌈(g²−1)/30⌉`, `A_lo = ⌈(g²+1)/30⌉`; equal iff `g² ≡ 19 mod 30`.
40. E5 (L176-179): "Each gear g > q strikes exactly two of the g subclasses mod M_q·g of each class, one per leg. It removes nothing below A_up."; blind count "takes at most two consecutive values."
41. E6 (L181-182): "Gears above q delete no class; they only refine. Among copies j ≥ 0 of S_q, those acted on by no gear above q are exactly {0} and the copies with both legs prime."
42. E7 (L184): "Check, not a proof: all 495 classes of machine 13 hold a revealed copy with j < 10⁶. The latest first revealed copy is in class 548, at copy 35583 (re-checked)."
43. E8 (L186): "Machine-gears-only theorem: some copy of the range is struck by no gear ≤ q."
44. F1 (L189-191): "Both strike copy j ⇔ (30j)² ≡ 1 mod pq"; four classes; "For twins, w = p+1 exactly."
45. F2 (L193): "Per period pq: 4 copies struck by both, 2(q−2) by p only, 2(p−2) by q only, (p−2)(q−2) by neither (CRT)."
46. F3 (L195-197): "both gears act iff c > d; c is constant on each class of p mod 15d (the table in 3.E was re-checked for p < 6000)."
47. F4 (L199): "Twins occur only for p ≡ 11, 17, 29 mod 30." Formulas "re-checked for all twin pairs with p < 200000".
48. F5 (L201-207): first-strike separation `J_q − J_p` formulas "hold with 0 mismatches over: 2158 twin pairs, 2135 cousin pairs (including (7, 11)), 4294 sexy pairs, all with p in 7..199999, using exact rational comparison." "The brief listed this as UNRESOLVED; this assembly settled it."
49. F6 (L209-213): sexy pairs, two constructions (p ≡ 11 mod 90; p ≡ 73 mod 90); "Neither gear acts for p > 11 in (i) or for p ≡ 73 mod 90 in (ii)." "Re-checked: 32 pairs with p < 6000."
50. F7 (L215-219): "Type-C twins (p ≡ 29 mod 30) have exactly two joint copies below about q² that are not acted on by both gears"; "Twins at 11 or 17 mod 30, and all cousins, have neither kind."
51. F8 (L221-225): "p strikes c_q iff p | d²+10 or d²+12 (q² ≡ 19 mod 30), or p | d²+28 or d²+30 (q² ≡ 1 mod 30)." For d ≤ 20, d < p, p ≤ 20000: p strikes c_q exactly for (13,17), (17,19), (23,31), (29,41), (67,83); q strikes c_p exactly for (17,23), (19,23), (31,43), (41,59), (83,103); "among twins, (17,19) is the only pair with a hit."
52. G, earlier laws carried (L228-233): strike law `j ≡ ±a_g mod g`; squaring law; mirror `j → −j`; leg rule ("two copies D apart are both struck by g iff g | D, 15D−1 or 15D+1"); locator closure ("a class protected against all gears up to X has modulus divisible by X#/30"); the barrier.
53. 3.A reachability of each leg (L269-273): "(−28/h) = (h/7)", "(−12/h) = (−3/h)", `(−10/h) = 1` iff h mod 40 in the listed set, `(−30/h) = 1` iff h mod 120 in the listed set.
54. 3.A local factors (L274-279): "Products up to h < 200000 (numerical): 0.026292 (case 1) and 0.010835 (case 19). Summed predictions: 298.94 and 125.08, against raw survivors 233 and 95. Inert gears: 4514/17981 (case 1) and 4474/17981 (case 19)."
55. 3.A `p1` table and `p2` (L281-295); "Gear 7's reach is periodic in n with period 7" (L295).
56. 3.B cofactor ordering table and formulas (L299-313).
57. 3.C offset tables and separation `(k', sign)` (L316-324).
58. 3.D shelf decomposition: size by class (L327-332), e.g. "(17,2) → (2g−4)/15".
59. 3.E twin, cousin, sexy formulas and least-c tables (L337-354): e.g. "J_q − J_p: (7−2p)/15 (A), (2p+11)/15 (B), 0 (C)"; "Cousins never have c ≤ 4."

### c. UNEXPLAINED REGULARITIES

1. Least-c constancy (L197, L361): "c is constant on each class of p mod 15d"; "Why the least-c table is constant on p mod 15d. The argument gives only p mod 30d."
2. Raw survivors against the product prediction (L278, L358): "Summed predictions: 298.94 and 125.08, against raw survivors 233 and 95"; "The raw/product ratios at 200000 are 1.283 and 1.317."
3. Sexy pairs (L362): "each pair in classes 11 and 73 mod 90 has exactly one split copy and the other classes have none. This is measured only for p < 6000."
4. E7 (L184): all 495 classes of machine 13 hold a revealed copy below 10⁶; "Check, not a proof".
5. Shelves of size ≤ 2 are only those of 7, 11, 17 on the checked range (L84). No argument given beyond the size formula.
6. k0 occurrence counts 488, 507, 497, 508 over the first 2000 gears (L131). No mechanism given.
7. Inert-gear counts 4514/17981 (case 1) and 4474/17981 (case 19) (L279). No mechanism given for the near-equal counts.
8. B12 counts (L66-70): case 1 / case 19 = 233/95 at n=1, 513/157 at n=2, 167/327 at n=3. No mechanism given for the change with n beyond "Gear 7's reach is periodic in n with period 7" (L295).
9. Silent gears: 576 of 3242 below 30000 (L101). Count reported without mechanism.
10. M210: "gear 11 deviates, to 298" (L158). No mechanism given.
11. SKEW (L364): "its raw least-cofactor set has an extra value 19 from the j ≥ 1 boundary, not traced gear by gear."
12. F8 lists as printed (L222-223): the larger gear of each "p strikes c_q" pair is the smaller gear of the corresponding "q strikes c_p" pair (17, 19, 31, 41, 83). The document does not remark on this.

### d. OWNER'S WORDS

none attributed to the human. Three references to "the brief":
- "Earlier brief: 'gears do not strike below their square'" (L239). Outcome: refuted, "Gear 13 strikes copy 3 (91 = 7·13). There are 1043 such strikes (gears < 500, copies < 3000)."
- "The brief listed this as UNRESOLVED; this assembly settled it." (L207), about F5.
- "That broke the brief's rule: the run passed the 300 s foreground limit" (L372).

### e. CLOSINGS

Section 2 ("The statements refuted", L235-259) closes 21 statements, each with a refuting instance; all class (i):

1. "gears do not strike below their square" (L239): "Gear 13 strikes copy 3 (91 = 7·13)."
2. Case-1 inert rule written purely with characters (L240): "False at h = 7 alone: 7 divides 28".
3. n = 3 "0 mismatches" (L241): "g = 17, legs (359, 361), 361 = 19². The refuter had counted copy J+n−1, not the n-th missed copy."
4. Protection bound with B = 30 in both cases (L242): "Fails in case 19. g = 13: copy J+3 = 9, legs (269, 271), is protected (17² = 289) ... Also g = 43 ... and g = 47".
5. "Silence propagates to the next gear" (L243): "g = 17 is silent; gear 19 strikes leg 361 at copy 12 = j_19, on its own shelf."
6. "Gears above p_i never strike shelf copies" (L244): "Gear 13 strikes copy 3, which lies in shelf(7) = [2, 4). The strike does not act."
7. "Every shelf contains a revealed copy" (L245): "Shelf 17 = {10, 11} and shelf 29 = {28, 29, 30, 31} have none."
8. Mirror argument using only "shelf ⊂ (0, P)" (L246): "Insufficient: shelf 7 has top/P = 4/7. Needs the P/2 bound."
9. Silence criterion printed as `(off − 2δ)g ≤ δ²` (L247): "Sign slip; it is the exact negation of the true criterion."
10. Separation with `t_g` itself giving the four slopes (L248): "The four slopes need min(t_g, g − t_g)."
11. Cofactor window (L249): "Correct form is [g²/f, g'²/f)."
12. d1/d2 value set without 2 and 8 (L250): "d2 = 8 for class 11 and d2 = 2 for class 29."
13. "The first-strike exception set follows from T" (L251): "M210: exceptions 11, 13, …, 79 (13 gears). Argument (i) withdrawn."
14. "Spoke set, k0 ≤ 13, mirror, c_g location, silence constants follow from T" (L252): "M210, M2310, SKEW (D6)."
15. SKEW "no gear ≥ 11 is mirror-symmetric" (L253): "Too weak. No gear ≥ 7 is".
16. M210 "seven offsets" (L254): "Six offsets ... plus a deviation at gear 11."
17. "h_lo ≠ g ⇒ c_g missed" (L255): "The clause alone does not prove it."
18. Type-C twins "non-acting joint copies = 2" (L256): "Correct only as 'not both acting'. With 'neither acts' the count is 1 (j*)."
19. `isqrt(H) = g + off/2 − 1` for every silent gear (L257): "Fails at g = 23 (off = 20). The deferral conclusion is unaffected."
20. Cousin pairs 2134 (L258): "The count is 2135, including (7, 11)."
21. Sexy split copies, least-c constancy on p mod 30 (L259): "Fails. Constancy is on p mod 15d (the earlier s6 run's 'FAIL' was a modulus error)."

Other closings:

22. B8 (L48). Class (iii): the density statement is limited to "each fixed finite H" and attributed: "This follows from CRT and Dirichlet." The full-sieve version is listed as not established (L358).
23. The barrier (L233, L366). Class (ii) as written: "without acting there is a total blame map, b(j) = lpf(30j−1)"; "The barrier shows any such statement must involve acting; none was produced."
24. `sc1_box.py` at M = 17017 (L371). Class (v): "The run at M = 17017 (about 1.7·10⁸ pairs) was not started." No reason stated.
25. "Ranges the angles did not push further" (L373-380). Class (v): seven ranges listed, no reason stated.
26. Stopped computations that were replaced (L369-372): `shelf_struct.py` part 1 ("exceeded 290 s with no output and was stopped"), `sc2_tower.py` first version ("exceeded its 420 s budget"), `asm_1_missed.py` first version. Stopped with a stated reason (time limits); each replaced by a run that completed.

### f. LOOSE ENDS

Section 4, "What was not established" (L356-366), ten items, none picked up later in the document:

1. L357: "Whether infinitely many gears g have c_g revealed. Equivalently, whether g²+28, g²+30 (resp. g²+10, g²+12) are simultaneously prime for infinitely many prime g."
2. L358: "Whether survivors of the full sieve over all h < g have density equal to ∏_{h<g} w_h. Only the fixed-H statement is proved."
3. L359: "Closed forms, in terms of L-values, for the two singular-series constants."
4. L360: "Survivor censuses of the n-th missed copy for n ≥ 4. The classification is stated for general n but checked only for n ≤ 3."
5. L361: "Why the least-c table is constant on p mod 15d ... There is also no general-d rule for which classes give c ≤ d."
6. L362: "A proof that, for sexy pairs, each pair in classes 11 and 73 mod 90 has exactly one split copy and the other classes have none."
7. L363: "An M210 crossover law and silence criterion. That they differ from the real machine is argued, not measured."
8. L364: "The SKEW boundary effect ... not traced gear by gear."
9. L365: "Enumerated-class checks of the shelf–survivor identity beyond machine 23. Only the equivalent predicate form was checked beyond it."
10. L366: "Which acting-based statement forbids a total blame assignment. The barrier shows any such statement must involve acting; none was produced."

From section 5 and the re-check notes:

11. L371: the exhaustive affine-stabiliser search "was run only up to M = 1001".
12. L373-380: raw strike enumeration to gear 2000 ("gears 2000–9000 have only windowed spot checks"); raw crossover check to gear 5000; raw joint-class scans to p ≤ 260; least-c search to p < 6000; acting-escape scan to p < 20000; revealed copies to j ≤ 300000; cut and class-coverage sweeps to 10⁶ copies.
13. B11 "Re-checked for case 19, g < 20000" (L62); no case-1 re-check range is stated.
14. B5 raw check "for the first 60 gears" only (L40).

### g. CONSTRUCTION ARGUMENTS

1. A1 (L8): "Writing the struck leg as g·h, this is exactly h ≥ g." Complete as stated.
2. A2 (L10): "the least prime factor p of a composite leg has p² ≤ leg, so p acts." Complete; exception "Copy 0".
3. A3 (L12): "The least prime factor of that leg acts on the same copy." Complete.
4. B1 (L28): "In case 1 the upper-leg reading first reaches (g²−2, g²), which g strikes because it contains g². This step is needed in the proof." Complete.
5. B2 (L31): "Otherwise g would divide 10 or 12 (case 19), or 28 or 30 (case 1). The only prime ≥ 7 dividing any of these is 7, which divides 28, and gear 7 is a case-19 gear." Complete.
6. B3 (L33): "The next gear satisfies g'² ≥ (g+2)² > g²+30." Complete.
7. B4 to B7 to B8 (L35, L44, L48): c_g survives every smaller gear iff both legs prime; each h excludes 0, 2 or 4 classes. Stopped at L48 "Only for each fixed finite H" and L357-358 ("Whether infinitely many gears g have c_g revealed"; "Only the fixed-H statement is proved").
8. B9 (L54): "So exactly g−2 of every g consecutive copies above the square are missed." Complete.
9. B10 (L59): "Proof: p1 ≤ 2 forces g ≤ 45." Complete.
10. C4 (L99): "It is a theorem. The lower-leg edge case g(g+off)+2 = g'² is proved impossible: it forces g ∈ {7, 17, 31}, and none of those has a matching gap." Complete.
11. C8 (L114-115): "the host is the largest prime ≤ isqrt(H) ... isqrt(H) = g + off/2 − 1 fails only at g = 23 (off = 20). Even there the largest prime is the same." Complete.
12. C11 (L121): "Every acting strike on shelf(p_i) comes from a gear ≤ p_i. So R_i = S_i ∩ V(p_i)". Stopped at L245: "Every shelf contains a revealed copy" refuted by "Shelf 17 = {10, 11} and shelf 29".
13. C12 (L123): "No shelf contains a mirror pair (j, P−j) ... since every shelf element is below P/2." The weaker form stopped at L246: "Insufficient: shelf 7 has top/P = 4/7."
14. Silence does not propagate (L243): "g = 17 is silent; gear 19 strikes leg 361 at copy 12 = j_19, on its own shelf."
15. D6 (L152-159): what follows from `T` alone and what does not. Stopped at L154: "T does not imply the following; each is refuted by a variant machine in which T holds".
16. E3 and E6 (L170-172, L181): "The integer intersection of the whole tower is {0}."; "Gears above q delete no class; they only refine." Stopped there.
17. E5 (L176-178): "Each gear g > q strikes exactly two of the g subclasses mod M_q·g of each class, one per leg. It removes nothing below A_up." Stopped there.
18. E8 (L186): "Machine-gears-only theorem: some copy of the range is struck by no gear ≤ q." Stated without the argument.
19. F1-F2 (L189-193): "Both strike copy j ⇔ (30j)² ≡ 1 mod pq"; per period "4 copies struck by both ... (CRT)". Complete.
20. F8 (L221): "p strikes c_q iff p | d²+10 or d²+12 ... or p | d²+28 or d²+30". Complete.
21. The barrier (L233): "without acting there is a total blame map, b(j) = lpf(30j−1)." Stopped at L366: "Which acting-based statement forbids a total blame assignment ... none was produced."

---

## Document 4: research/proof/short_letter_row.md (lines 1-755, whole file)

Header: "Node 4.i.a.i.a - THE SHORT-LETTER ROW: how high the row `v = a_L` of the adjacent-pair dictionary reaches" (L1). Parent node 4.i.a.i, the availability gate (L3). Handed-forward statement quoted from the parent at L6-10: "*the row `v = a_L` of the level-2 dictionary of `M` is empty above `c F(M)`*".

### a. OBJECTS

1. Machines and rung (L26): "Machines `M_0 = {5}`, ..., `M_8 = {5..31}`; a **rung** is `(M, q')` with `q'` the incoming gear."
2. `F(M)`, `F_2(M)` (L27-28): "Gaps are cyclic over the full period, `F(M)` the largest, `F_2(M)` the largest sum of two adjacent gaps."
3. Letters (L28-30): "`a_L = min(2u_{q'} mod q', q' - 2u_{q'} mod q')` and `b_L = q' - a_L` (file 05 T1), and `3 a_L = q' -+ 1`."
4. The dictionary (L32-34): "`D[a][v]` = the number of positions of the period at which a gap of size `a` is immediately followed by a gap of size `v`; `Dict_2(M) = { (a,v) : D[a][v] > 0 }`".
5. Row and row maximum (L38-39): "`R(v) := { a : (a, v) in Dict_2(M) or (v, a) in Dict_2(M) }` (the sizes that ever sit next to a v-gap)", "`r(v) := max R(v)`, 0 if empty".
6. Short-letter row, long-letter row, padded row (L42-43): "`R(a_L)`", "`R(b_L)`", "`R(q')`".
7. `a_hasM` (L12): "`a_hasM = max { a : (a, a_L) in Dict_2(M) }`".
8. The deficit (L47): "`d(v) := min( F(M), F_2(M) - v ) - r(v) >= 0`".
9. The endpoint cost (L55-57): "`c_p(v) := | T_p union (T_p - v) |` in {2, 3, 4}", "the number of residues mod `p` forbidden to the left end of a `v`-gap".
10. `Leg(v)` (L61-65): "`{ p prime >= 5 : c_p(v) <= 3 } = { p : p | v (3v-1) (3v+1) }`"; "the gears that can **close an entire `v`-gap**, i.e. carry it as an interior piece of a fusion".
11. `C_5(a, v)` / `C_p(a, v)` (L331, L520): "`|T_5 u (T_5 - a) u (T_5 - a - v)|` for the number of gear-5 classes the whole three-opening configuration costs".
12. The pair filter (L262-269): the 6 impossible classes `(a mod 5, v mod 5)`.
13. The local contrast (L294): "`delta(v) = r(v) - (r(v-1) + r(v+1))/2`, which cancels any smooth decline".
14. `r5(v)` (L312-313): "the largest realised `a <= min(F, F_2 - v)` in a gear-5-allowed class".
15. Residue-explained and unexplained parts of the deficit (L318-322).
16. Holes of a row (L111, L414): "Realised sizes below `r(a_L)` that are absent from the row".
17. `G(v)` (L439): "`G(v) := v + r(v)`, the longest span of two adjacent gaps one of which has size `v`".
18. Closer (L348-349): a gear that "can strike both ends of a gap of size `v` in one copy".
19. Striker census and striker map (L337-344, L377-385): which gears block each interior column; "sole-striker columns".
20. The LP vehicle (L117-119, L273-275, L532-537): "`two_gap_geometry(W, a)` prescribes the three openings `0, a, W`, `decide_star` returns an exact rational Farkas certificate or an exact in-polytope witness"; held gears; `RelaxStar` `dead` clause.
21. Twin rungs (L113, L394-397): rungs "where `q' - 2` is prime and in `M`"; rungs with `q' + 2` prime.
22. The residual band (L595-601): the sizes between the deep-chain cap and the top of the gate, e.g. "`[15, 35]`".

### b. EXACT LAWS

1. Instrument ladders (L176-177): "`F = 2, 5, 7, 11, 18, 25, 34, 43, 58` and `F_2 = 4, 7, 11, 16, 25, 31, 39, 55, 68` at `M_0 .. M_8`". Status: gate passed.
2. `D = D^T` (L178-179, L750): "9 of 9 machines | mirror `k -> P - k` + verified".
3. The row (L179, L191-201): "`r(a_L) = 2, 0, 3, 7, 12, 20, 25, 35`" at rungs 5->7 .. 29->31, and 46 at rung 31->37. Status: exact, full periods.
4. Endpoint cost closed form (L57-59, L183-185, L748): "`c_p(v) = 2` iff `p | v`; `c_p(v) = 3` iff `p | 3v - 1` or `p | 3v + 1` ...; `c_p(v) = 4` otherwise"; "1800 of 1800 `(gear, size)` cells | proved (file 05 (C)) + verified".
5. Free caps (L45, L753): "`r(v) <= F(M)` trivially and `r(v) <= F_2(M) - v` by the definition of `F_2`"; "`r(a_L) <= F_2(M) - a_L` | 9 of 9 rungs | proved (parent 3.2), cited".
6. THE PAIR FILTER (L262-269, L746-747): "(proved here; exact and machine-independent)"; "exactly **6 of the 25 pairs `(a mod 5, v mod 5)` are impossible** -- `(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)`"; forbidden neighbour classes "**`c_5(v) - 2`**"; "0 of 872 pairs ... lies in a forbidden class" (7 machines to `{5..23}`).
7. The letter's gear-5 class (L277-279): "`c_5(a_L) = 2` iff `5 | a_L`, and `= 3` iff ... `5 | q' -+ 2` (never `5 | q'`). Measured `c_5(a_L) = 3, 4, 4, 4, 4, 3, 2, 2, 3` at the nine rungs". Status: derived from `3 a_L = q' -+ 1`.
8. Row-height separation (L282-289, L751): "Every `c_5 = 4` rung is at or below 0.667; every `c_5 <= 3` rung is at or above 0.735." Status: measured, 9 of 9 rungs.
9. Ratio (L206-210): "`r(a_L)/F = 1.000, 0.000, 0.429, 0.636, 0.667, 0.800, 0.735, 0.814, 0.793`"; `r(a_L) <= 0.85 F` holds at 8 of 9 rungs. Status: measured.
10. Local contrast (L296-310): ordered `c_5 = 2 > 3 > 4` at 6 of 7 machines; exception `{5..17}` "(2 and 3 inverted)". Status: measured.
11. `r(v) <= r5(v)` (L313): "is proved". Deficit split (L318-322): residue-explained 0, 1, 0, 3, 0, 0, 0, 1; unexplained 0, 3, 3, 3, 3, 4, 8, 9 at rungs 7..37. Status: measured.
12. Minimum of `C_5` (L332-334): "The maximising `a` attains the MINIMUM of `C_5(., a_L)` over the admissible `a` at **7 of 8 rungs** (all but 31->37)". Status: measured, 1 exception.
13. Extremal cell (L334-344): rung 23->29, `(25, 10)` at `x_0 = 4,731,515`, "`x_0 = x_1 = x_2 = 0 (mod 5)`", `C_5 = 2`; "every gear of `M` used and gear 5 carrying 10 of the 33 blocked columns". Status: one instance.
14. THE CLOSER LAW (L348-354, L749): "(proved here)"; "**the only gears that can close an `a_L`-gap of `M` are `q'` itself, and `q' + 2` when `q' = 2 (mod 3)` and `q' + 2` is prime.**" Verified 9 of 9 rungs (L356-372).
15. Gear 5 inside a 10-gap (L387-390, L755): "gear 5 blocks exactly `4 = 2 x 2` of every 10-gap's 9 interior columns at every single occurrence (973,480 = 4 x 243,370), which is forced". Status: forced + verified, 243,370 of 243,370.
16. Twin structure (L399-404): "**No separation whatsoever**" in row height between twin-below, twin-above and neither. Status: measured, 9 rungs.
17. Holes (L425-435): "**Every hole the filter predicts is observed, 8 of 8 rungs, and there are 0 to 2 extras per rung.**" Status: measured.
18. THE PINNED LETTER (L453-454, L752): "(measured; 8 of 8 rungs, one of them out of sample). `F(M) <= a_L + r(a_L) <= F(M) + 3`"; `G(a_L) - F = +2, 0, +2, 0, +3, +1, +2, 0` (L446). "It is measured, not proved." (L473).
19. Not a general-size property (L459-460): "`G(v) > F + 3` at 23 of 41 sizes at m29 and 28 of 55 at m31, and `G` reaches `F_2` at `v = 20, 25, 30, 35` at m29".
20. `d(v) = 0` fractions (L239-241): "2/2, 3/4, 4/7, 3/10, 6/17, 5/23, 4/33, 5/41, 6/55 of the realised sizes at `M_0 .. M_8`". Status: measured.
21. Non-monotone profile (L244-245): "not monotone at 7 of 9 machines"; m29 profile printed at L248-254.
22. Long and padded rows (L231-235): "`r(b_L) = 0, 0, 0, 5, 7, 13, 15, 27, 40` and `r(q') = -, -, -, -, -, 5, 8, 14, 30`"; "The long letter's row is below the short letter's at every rung, and the padded row below that".
23. Row occurrence counts (L215-226): "The top of the row is thin -- 6, 8 and 4 occurrences per period at the three rungs".
24. Per-letter counting statement (L519-523): "The number of admissible `x_0 (mod prod S)` is `prod_{p in S} (p - C_p(a, v))` ... This vanishes only if some `p in S` has `C_p = p`, which needs `p <= 6`, i.e. `p = 5`." Status: argued ("one line of counting", L517).
25. LP certificates (L539-548, L556-571, L754): "14 of 14 cells certified, 0 unsound" at m19 and m23 (14,134 and 79,483 exact operations); m29 "8 of 8 cells certified, 270,070 exact rational operations in total"; "22 of 22 cells + 3 tightness checks at m19, m23, m29 | exact rational certificates".
26. CERTIFIED SCAN-FREE (L577-580): "The row `v = 8` of `Dict_2({5..19})` is empty above `a = 20`; the row `v = 10` of `Dict_2({5..23})` is empty above `a = 25`; the row `v = 10` of `Dict_2({5..29})` is empty above `a = 35`."
27. Statement ladder at rung 29->31 (L505-511): trivial 43; proved pair cap 45 "VACUOUS"; pair filter 43 "vacuous at this rung"; pinned letter 36 "measured"; `r(a_L) = 35` "certified scan-free by LP duality".
28. Residual band at rung 29->31 (L597-603): certified top 35, band `[15, 35]` with 21 realised sizes (`J_max = 5`, measured), `[13, 35]` with 23 (`J_max = 6`, universal); "The band's minimum slack equals the global budget slack, 16".
29. Implied constant (L469-470): "`c = 1 - (a_L - 3)/F(M) = 0.857, 0.727, 0.833, 0.800, 0.794, 0.837, 0.845`".
30. Ninth rung values (L651-653): "`r(12) = 46`, `mult(12) = 109,884,182`, `r(b_L = 25) = 40`, `r(37) = 30`".
31. Zeroth-order kill (L273-275): "at m19 the cell `(21, 8)` -- class `(1, 3)` -- is killed by that clause alone, with no LP run at all."

### c. UNEXPLAINED REGULARITIES

1. The pinned letter (L453-454, L473, L704-707): 8 of 8; "It is measured, not proved"; "Why the system may not be able to do that: not yet shown ... So the mechanism is NOT in hand".
2. The flat ratio (L209-210, L681-684): "`0.667, 0.800, 0.735, 0.814, 0.793` -- flat, at four fifths"; "no sign in the data of a `c` that improves as the machine grows".
3. The unexplained part of the deficit (L322-328): "**unexplained** | 0 | 3 | 3 | 3 | 3 | **4** | **8** | **9**"; "what is left is a covering-capacity fact with no closed form on file."
4. The height separation on `c_5(a_L)`, 9 of 9 (L288-289), next to "**But the filter does not explain the HEIGHT.**" (L312).
5. The extra holes (L431): `4` at rung 17, `17` at rung 23, `17, 19` at rung 29, `31` at rung 31, `45` at rung 37. "0 to 2 extras per rung"; no mechanism given.
6. The maximising `a` minimises `C_5` at 7 of 8 rungs; the exception is 31->37 (L332-333). No reason given for the exception.
7. `G(a_L) = F` exactly at rungs 13, 19 and 37 (L446); at 31->37 "`G = 58 = F` exactly" (L463).
8. Local contrast inverted at `{5..17}` only (L300). No reason given.
9. Held gears needed by the certificates at m29: 0, 3, 1, 2, 1, 0, 2, 0 for `a = 36..43` (L559-566); "Only `a = 37` needed a third held gear" (L570). No mechanism given.
10. "three different routes, all silent at the same rung" (L620-623).
11. m29 profile (L256-258): "every multiple of 5 (`20:35, 25:30, 30:25, 35:20`) stands above both its neighbours by 7 to 10, and the sizes `= +-1 (mod 5)` ... sit at the bottom." The filter gives the classes; the amount (7 to 10) has no mechanism given.
12. "`#v` with `G(v)` in `[F, F+3]`" = 28/33 at rung 29 against 14/23, 14/41, 18/55 at rungs 23, 31, 37 (L451). No comment in the document.

### d. OWNER'S WORDS

none attributed to the human. References to "the brief":
- "**S2 (the brief's row bound).** `r(a_L) <= 0.85 F(M)` at every rung." (L90). Outcome (L206-208): "holds at 8 of 9 rungs and is REFUTED at rung 5->7".
- "The brief asked whether the `a_L`-gap's residue configurations can be enumerated by CRT on the small gears, so that the row's emptiness above `c F` becomes a computation per LETTER rather than per machine. The answer is no, and the reason is one line of counting." (L515-517).
- Item numbers of the brief are cited in headings (items 1 to 6: L189, L260, L346, L392, L501, L587, L742).

### e. CLOSINGS

Section 8, "Dead ends, each with its refuting instance" (L720-740):

1. "`r(a_L) <= 0.85 F` as a uniform statement." (L722-723). Class (i): "Refuted at rung 5->7: `r = F = 2`."
2. "The row reaches its free cap `min(F, F_2 - v)`." (L724-725). Class (i): "5 of 41 sizes at m29 and 6 of 55 at m31 reach it; `d(a_L) = 3, 4, 8, 10` at the top four rungs."
3. "The rows of `Dict_2` are initial segments." (L726). Class (i): "Refuted at 4 of 8 rungs (10 holes at rung 31->37)."
4. "The deficit `d(v)` is ordered by `c_5(v)`." (L727-728). Class (i): "holds at 3 of 7 machines".
5. "The twin structure of `q'` predicts the row height." (L729-731). Class (i): "twin rungs give `1.000, 0.429, 0.667, 0.814`, non-twin rungs `0.000, 0.636, 0.735, 0.800, 0.793`".
6. "A residue obstruction specific to `a_L` explains the row." (L732-734). Class (i): "the residue-explained share of the deficit is `0, 1, 0, 3, 0, 0, 0, 1` against unexplained `0, 3, 3, 3, 3, 4, 8, 9`".
7. "The row's emptiness is a finite computation per letter size." (L735-737). Class (ii), cited to 4.2 (L519-523); the document calls it "the counting argument" and "one line of counting" (L517).
8. "`r(a_L) <= F_2 - a_L` as a useful cap." (L738-740). Class (i): "vacuous at rung 29->31"; "exceeds the measured row by 10 (`56` against `46`)".

Other closings:

9. The height of the row (L327-328, L486-487, L662-663, L693). Closed by the document's own label, no refuting instance: "what is left is a covering-capacity fact with no closed form on file"; "it has no closed form on file"; "The row's height is a covering capacity, not an arithmetic of the letter."; "The capacity half is untouched".
10. The row's mechanism on the band (L617-620). Class (i): "No, and the reason is sharp ... at the rung that matters `a_L = 10 = 0 (mod 5)`, so `c_5(a_L) = 2` and the filter forbids NO neighbour class at all."
11. The certificates as a general proof (L584-585): "It is not a proof for all `M`: the certificates are per-machine objects, and section 4.2 says no per-letter enumeration can replace them."
12. Stop rules by citation (L138-145), used at L228-229 "(cited, not re-derived)" and L326 "cited".
13. Outside prior art (L673): "Outside the project: not checked (no web access)."
14. Scorecard refutations (L153-156): S3 first clause, S4 within-machine median clause, S6. Class (i), with counts.

### f. LOOSE ENDS

1. "**It is measured, not proved, and proving it is the single thing this branch hands forward.**" (L689), the pinned letter.
2. Child 1 (L712-713; L707-709): "*The pinned letter on the counterfactual family* ... if the pinned letter survives 60 family members it is structural; if it breaks it is an accident of the real teeth." Not run in this document.
3. Child 2 (L714-718): "*The certificate as a family, not as instances* ... whether the dual weights at the cell `(a, a_L)` have a form in `a` and `a_L` that survives the machine, which would turn the per-machine certificates into a per-rung lemma."
4. "Why the system may not be able to do that: not yet shown." (L704).
5. "The capacity half is untouched and it is the larger half, growing 3, 3, 3, 3, 4, 8, 9 across the rungs." (L693-694).
6. The extra holes (L431): no follow-up.
7. "That is where the parent branch's TOP LAW lives." (L614-615).
8. "between `c F` and the deep-chain cap `(F + q')/J_max` the CHAIN statement remains." (L593).
9. No LP certificates at rung 31->37 (m31); the vehicle was run at m19, m23, m29 (L174).
10. The striker census runs to `{5..23}` only (L172, L382-385).
11. "the pattern of the LP lane's own ladder (more held gears, primorial cost) reappears inside one row" (L570-571). No follow-up.
12. The 31->37 exception to the `C_5` minimum (L333) and the `{5..17}` inversion of the local contrast (L300): no follow-up.
13. "Outside the project: not checked (no web access)." (L673).

### g. CONSTRUCTION ARGUMENTS

1. Endpoint cost (L52-59): "both ends are openings, so `x` must avoid `T_p` and `x + v` must avoid `T_p`". Complete as stated.
2. Free caps (L45): "`r(v) <= F(M)` trivially and `r(v) <= F_2(M) - v` by the definition of `F_2`". Stopped at L14-15: "**vacuous at the rung that matters** (rung 29->31: `F_2(m29) - a_L(31) = 45 > 43 = F(m29)`)".
3. Pre-registered mechanism (L76-83): "Gear 5 blocks two of every five columns and is the machine's dominant blocker; the three openings cost it `|T_5 union (T_5 - a) union (T_5 - a - v)|` classes out of five ... so the letter's gear-5 cost is a statement about `q' mod 5` and `q' mod 3` and nothing else." Stopped at L312: "**But the filter does not explain the HEIGHT.**"
4. The pair filter (L264-266): "`x_0` must avoid `T_p union (T_p - a) union (T_p - a - v)`, a set of at most 6 residues; so for every `p >= 7` some `x_0 (mod p)` survives for EVERY `(a, v)`, and only `p = 5` can exclude a class outright." Stopped at L324-328: "The residue obstruction removes 0 to 3, and the unexplained residue GROWS".
5. The closer law (L350-354): "Every prime factor of `q' -+ 2` other than `q' + 2` itself is smaller than `q'`, hence already a gear of `M`; and both ends of a gap of `M` are OPENINGS of `M`, which no gear of `M` strikes." Stopped at L497-499: "but the reason the row STOPS where it does is not about that size's arithmetic, it is about how much blocking capacity `M` has left after making a gap of size `a`."
6. Gear 5 in a 10-gap (L387-390): "`10 = 0 (mod 5)` puts the two ends in one gear-5 class, and each of gear 5's two teeth then strikes the interior exactly twice." Complete.
7. Twin gear is big (L405-407): "the lower twin `q' - 2` enters `Leg(a_L)` as a BIG gear, and a big gear in `Leg` changes its endpoint cost from 4 to 3 out of `p >= 11` classes -- one part in eleven or more, against gear 5's one part in five." Stopped at L410: "the twin structure itself is irrelevant to the row."
8. Mirror (L178-179): "`D = D^T` at all nine machines (the mirror `k -> P - k`), so the row is side-blind and `r(v)` is one function, not two." Complete.
9. Mechanism assembled (L477-487): "Two independent things can stop it. 1. **The three openings themselves** ... 2. **The blocked columns.** `a + v - 2` columns must be covered by the gears of `M` avoiding three fixed positions. That is the same covering problem that defines `F` and `F_2`; it has no closed form on file". Stopped at L486-487.
10. Per-letter impossibility (L519-528): "for every `S` and every `(a, v)` not killed by gear 5 alone, admissible configurations exist mod `prod S`, for every `S`, however large." Stopped at L526-528: "it needs the machine's blocking capacity, and that is what makes it a per-machine statement."
11. Nothing above `F` to check (L573-575): "Since the same vehicle certifies `F(19) <= 25`, `F(23) <= 34` and `F(29) <= 43` outright at `k = 2` ..., there are no cells above `F(M)` left to check". Complete for three machines.
12. Gate ladder consequence (L589-593): "If `r(a_L) <= c F(M)` with `c < 1` were PROVED for all rungs ... above `c F` the largest piece of a fusion admits no `J >= 3` word, so the frontier there is `Rest_2` and the obligation is the PAIR statement". Stopped at the condition "If ... were PROVED" (L589).
13. The empty mechanism at the rung that matters (L617-620): "`a_L = 10 = 0 (mod 5)`, so `c_5(a_L) = 2` and the filter forbids NO neighbour class at all. The rung whose band matters most is exactly the rung where the residue mechanism is empty." Stopped there.
14. The candidate (L702-707): "What would have to break it: a machine `M` and an incoming gear `q'` with an adjacent pair `(a, a_L)` of span more than `F(M) + 3`. Why the system may not be able to do that: not yet shown. The pair filter forbids it only when `c_5(a_L) >= 3` and only for one or two residue classes; the `F_2` cap allows spans up to `F_2(M)`". Stopped at L704 / L706: "not yet shown"; "the mechanism is NOT in hand".

---

## Document 5: research/proof/small_K_theorem.md (lines 1-339, whole file)

Header: "The small-K theorems - working record" (L1). "PROVER-WRITER lane, round 53." Parent: `research/proof/dead_branches_reopened_2.md`, item 1, quoted at L4-6: "*Prove the small cases: the adversarial lemma to K = 10 is within reach as a written theorem; A(K)'s exact values to K = 5 or 6 by the dictionary mechanism. New mathematics, bounded, and the base a later induction would need.*" Finished statements are in `docs/proofs/20-adversarial-lemma-small-K.md` (L9-10); "this file is the working: what was pre-registered, what was verified, what failed" (L10-11).

### a. OBJECTS

1. Column, gear, strike (L19-20): "Column `k` is the pair `(6k-1, 6k+1)`. A **gear** is a prime `g >= 5`; it **strikes** column `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} (mod g)`."
2. Separation and arcs (L20-22): "`d_g = 2 u_g = 3^{-1} (mod g)`; the **short arc** is `a_g = min(d_g, g - d_g)`, the **long arc** is `g - a_g`, and `3 a_g = g -+ 1`."
3. Covers (L24-25): "A set `S` of gears **covers** `L` if there are phases (equivalently, integer translates of the run) making every one of `L` consecutive columns struck by some member of `S`."
4. `F(S)` and `A(K)` (L25-26): "`F(S)` is the least `L` that `S` cannot cover; `A(K) = max{F(S) : |S| = K, S a set of K distinct primes >= 5}`."
5. `W(K)` and the open lemma (L32-33): "`W(K) = (p_{K+1}^2 - 1)/6` with `p_{K+1}` the `(K+1)`-th prime above 3"; "The open lemma is `A(K) < W(K)` for all `K`."
6. Theorem A (L45-46): "For `K <= 10`, no `K` primes above 3, each striking two residue classes at its own separation `3^{-1} (mod g)` with any phase, cover `W(K)` consecutive columns."
7. Theorem B (L47-48): "`A(K) = 2, 5, 7, 16, 22, 28` at `K = 1..6`, with the mechanism (hole-distance dictionary of the small part + the domino supply of the big part) written out."
8. The type-lemma split (L156-158): "small means `g - a_g <= L-1`, i.e. `g <= 1.5 L`"; small pool `Sm(L)` (L208).
9. The split by `g < L` and `T(L)` (L158-160): "`T(16) = {5,7,11,13}`, `T(22) = {5,..,19}`, `T(28) = {5,..,23}`".
10. The counting filter (L161-163): "`sum_{g in S} maxstrike(g, L) + 2 (K - |S|) >= L`".
11. Hole count and matching filter (L180-193); auxiliary gears (gears outside the small part, L183, L190).
12. The head collision (L195-198).
13. The span lemma (L200-202).
14. Engines (L113-117, L127): engine (1) "a direct exhaustive search over the phases of an explicit prime set"; engine (2) "the type-reduced search over ALL primes"; "The 0/1 feasibility program over the type-reduced item list".
15. The distortion route's quantities (L223-232): `eta`, the localised `eta`, "`eta_max = sum_g max(4/g^2, min(1, 2/m_g) min(1, 2/g + 2/L))`, `m_g = L/Q_{<g}`", "`L*(S)` ... the least `L` with `eta_max < 1`", `L*max(K)`.
16. The union bound (L281): "`sum_g 2 ceil(L/g) / L`".
17. The tiler function `h_S(L)` (L322): named, not defined here.

### b. EXACT LAWS

1. Recorded ladder (L29-30): `A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88, 101, 115` at `K = 1..12`. Status: "Recorded exact values (`research/proof/arc_multiset.md` R1)".
2. `W = 8, 20, 28, 48, 60, 88, 140, 160, 228, 280` at `K = 1..10` (L32-33).
3. G1 (L113-115): "`F({5..q}) = 5, 7, 11, 18, 25, 34, 43, 58` at `q = 7, 11, 13, 17, 19, 23, 29, 31`" reproduced by independent exhaustive search.
4. G2 (L116-117): the type-reduced search over all primes "reproduces `A(1..6) = 2, 5, 7, 16, 22, 28`".
5. G3 (L118-120): "`F({5,7,11,17}) = F({5,7,11,19}) = 16`, `F({5,7,11,23,29}) = F({5,7,11,23,31}) = 22`, `F({5,7,11,17,23,37}) = F({5,7,11,13,19,47}) = 28`."
6. G4 (L121-123): "Every type-reduced cover found at `K <= 5`, `L < A(K)` (47 of them) is realisable by an explicit set of distinct primes".
7. Theorem A (L127-133, L330-331): "**infeasible at `L = W(K)` for every `K = 1..10`** - the literal statement, with no appeal to monotonicity". Status: "proved, the case work by reasoning, the ten instances by exact finite certificate."
8. Infeasible at `L = A(K) = 2, 5, 7, 16, 22, 28, 37, 45, 68, 88` and explicit covers of `A(K) - 1` columns listed (L135-148). Status: certified / explicit.
9. Ratio (L151-152): "`A(K) < W(K)` at `K = 1..10`, ratio `0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31`."
10. Theorem B (L332-334): "proved; `K <= 3` entirely by reasoning plus a twelve-line table, `K = 4, 5, 6` by reasoning down to 5, 18 and 53 stated cases each settled by exhaustive enumeration."
11. Big-gear bound (L158-159): "a gear `g >= L` meets each of its classes at most once in the run and so strikes at most TWO columns." Status: stated with its reason.
12. Case table (L167-172): cases surviving the counting filter 0, 1, 5, 18, 53 at `(K, L) = (2,5), (3,7), (4,16), (5,22), (6,28)`; "every case is closed" (L178).
13. `K = 4` (L180-183): "**all five cases close on one number each**: the largest number of columns of a 16-run the small part can strike ... is 11, 13, 13, 11, 14 ... leaving 5, 3, 3, 5, 2 holes against the 4, 2, 2, 2, 0 that the auxiliary gears could take."
14. `K = 5` (L184-191): "14 of 18 cases close on the hole count; 4 need the matching filter".
15. `K = 6` (L192-193): "51 of 53 close on the hole count; two need the matching filter (`{5,7,11,17}` and `{5,7,11,17,23}`)."
16. The head collision (L195-198): "`maxstrike(5,L) + maxstrike(7,L)` is 12, 16, 20 at `L = 16, 22, 28` but the two gears can strike together at most 11, 15, 18 columns - a deficit of 1, 1, 2." Status: "(new ...)", computed.
17. The span lemma (L200-202): "a pair of columns at distance `t` inside a run shorter than the gear is struck by `g` only if `t = a_g` (t even, `g = 3t -+ 1`) or `t = g - a_g` (t odd, `g = (3t -+ 1)/2`). At most two primes span any distance, and the distance names them." Status: "(new in this form)"; proof in `docs/proofs/20`.
18. Second route (L208-213): at `L = A(K)`, "1, 1, 1, 35, 126 subsets at `K = 1..5`, **none covering**"; a cover found at `L = A(K) - 1`.
19. `A(3) = 7` by hand (L98): "2 cases, 4 hole sets, 12 pairings".
20. Audit, S5 (L234-237): "`L*max` = 2.00, 5.03, 10.32, 16.07, 24.98, 40.34, 76.55, 106.5, 158.9, 254.6, 632.9, 1025 at `K = 1..12`, below `W` through `K = 10` and above from `K = 11`." Status: arithmetic reproduced.
21. Audit, S4 (L239-242): "over every `K`-subset of the fourteen smallest gears, `K = 1..6`, the maximum of `L*` is attained at the `K` smallest gears, with no tie elsewhere." Status: numerical; "not tested above `K = 6`" (L95).
22. Audit, S3 (L244-252): five instances where "The envelope is BELOW the truth", e.g. "g = 5, L = 88 (K=6 window): true 0.16736 envelope 0.16000".
23. Audit, S2 (L260-274): nine covering sets with exact localised `eta` 0.7500, 0.9167, 0.6933, 0.6980, 0.8302, 0.9628, 0.9325, 0.9233, 1.0081; "Eight of the nine have `eta < 1` on an interval they cover."
24. Audit, part E (L279-285): union bound "1.083, 1.200, 1.296, 1.371, 1.438, 1.491, 1.550 at `K = 4..10`: vacuous everywhere"; head "contributes 0.2416 where their capacity is 0.6857"; margin "worth 0.44".
25. `F({5,7,11,13,17}) = 18` (L297, L100).
26. `A(11) = 101 < 308` and `A(12) = 115 < 368` (L320): "on the record as computations, not proofs here".

### c. UNEXPLAINED REGULARITIES

1. The ratio `A(K)/W(K)` (L151-152): "0.25, 0.25, 0.25, 0.33, 0.37, 0.32, 0.26, 0.28, 0.30, 0.31". Reported, no mechanism.
2. The `K` smallest gears are the worst set for the distortion budget (L239-242): "holds numerically ... the lane asserts it, it does not prove it".
3. The head-collision deficit 1, 1, 2 at `L = 16, 22, 28`, and "The counting filter's tight case is always `S = {5,7}`" (L195-198). Values reported; no derivation in this file.
4. Every optimal set listed in G3 contains `{5, 7, 11}` (L119-120). The document does not remark on it.
5. Every cover of `A(K) - 1` listed at L139-148 uses gears 5, 7 and (from `K = 3`) 11. The document does not remark on it.

### d. OWNER'S WORDS

none attributed to the human. The parent file's item is quoted (L4-6, above) and "the brief" is cited three times:
- "**Convention note, pre-registered because the brief uses the other one.**" (L35); "The brief's 'no K-set covers 17 or 23' is the other convention" (L38-39). Outcome (L299-302): "the statements proved are 'no 4-set covers 16' and 'no 5-set covers 22'. Both were proved; the brief's version follows from them by monotonicity, but it is weaker."
- "The brief names `{5,7,11,17}` and `{5,7,11,13,17}` as the optima at `K = 4, 5`." (L84). Outcome (L296-298): "`F({5,7,11,13,17}) = 18`, not 22; the optimum is `{5,7,11,23,29}` or `{5,7,11,23,31}`".
- The parent item (L4-6). Outcome (L328-334): "Two theorems written and proved"; and (L319) "No induction step."

### e. CLOSINGS

1. The distortion "positive" (L293-295; L287 "The record entry is therefore withdrawn"). Class (i): "the localised inequality is false (section 2, part D)"; instances L263-272, e.g. "`{5,7}` ... covers 4 ... 0.7500"; "Eight of the nine have `eta < 1` on an interval they cover" (L274).
2. The envelope `eta_max` as an upper bound (L244-258). Class (i): five instances, e.g. "g = 7, L = 60 (K=5 window): true 0.09167 envelope 0.08163".
3. "The brief's `K = 5` optimum is wrong." (L296-298). Class (i): "`F({5,7,11,13,17}) = 18`, not 22".
4. "The brief's convention is off by one." (L299-302). Corrected, not refuted by instance.
5. "The recorded one-paragraph proof of `A(3) = 7` is incomplete." (L303-313). Three gaps named; "The proof written in `docs/proofs/20` fills all three."
6. "The exhaustive DFS is not the tool at `K >= 7`." (L314-315). Class (i): "`A_exact(6)` takes 44 s and `K = 7` does not finish."
7. The type-lemma split (L156-158) replaced by the split by `g < L`: "at `L = 28` puts eleven gears in the small pool and leaves 462 subsets to check. The right split is by `g < L`".
8. P3 above `K = 6` (L95). Class (v): "not tested above `K = 6`", no reason given.
9. General `K` (L319-322). Left with a named residual: "nothing above extends to general `K`. The residual is unchanged: a lower bound on the tiler function `h_S(L)`."

### f. LOOSE ENDS

1. "**What is still not proved.** No induction step. `A(K) < W(K)` for `K >= 11` is untouched" (L319-320).
2. "The residual is unchanged: a lower bound on the tiler function `h_S(L)`." (L321-322).
3. "the base a later induction would need" (L6): the base is written; no induction follows in this file.
4. "a solver whose infeasibility proof is not independently checkable; the four corroborations are listed in `docs/proofs/20` Status." (L316-318).
5. `A(7..10) = 37, 45, 68, 88` rest on the 0/1 program (L72, L135); Theorem B's mechanism is written to `K = 6` only (L47).
6. "This is a correction to `the_wall.md` 5f and `distortion_method.md` R7 and section 6 item 3." (L294-295). This file does not say whether those files were edited.
7. S4 "not tested above `K = 6`" (L95).

### g. CONSTRUCTION ARGUMENTS

1. Big gears strike at most two columns (L158-159): "a gear `g >= L` meets each of its classes at most once in the run and so strikes at most TWO columns." Stopped: complete; feeds the counting filter (L163).
2. The span lemma (L200-202): "struck by `g` only if `t = a_g` ... or `t = g - a_g` ... At most two primes span any distance, and the distance names them." Stopped: complete in this form.
3. The head collision (L195-198): "the two gears can strike together at most 11, 15, 18 columns ... The counting filter's tight case is always `S = {5,7}`, and the deficit kills it." Stopped at `L = 28`, the last `L` computed.
4. `K = 5` matching cases (L184-191): "by the span lemma a distance of 5 is spannable only by `(3*5 -+ 1)/2 = 7, 8` and a distance of 2 only by `3*2 -+ 1 = 5, 7` - gears 5 and 7, which are inside `S` already"; "every one of those primes is below 22, so none of them is an auxiliary gear, and no pair forms at all." Complete for `K = 5`.
5. Finite check (L69-70): "The type lemma makes the pool finite at each level, so the statement 'no `K` primes cover `L` columns' is a finite check for each `(K, L)`". Complete.
6. Monotonicity (L74-75): "Since coverability is monotone decreasing in `L`, infeasibility at `L = A(K) <= W(K)` gives Theorem A." Complete.
7. Completeness of the second route (L210): "Any `K`-set's small part sits inside one such `S`, so the enumeration is complete."
8. Type reduction is sound (L121-123): every type-reduced cover "is realisable by an explicit set of distinct primes ... So the type reduction is not inventing covers." Checked at `K <= 5`.
9. Why the envelope fails (L254-258): "`sup alpha <= 2/m` ('a gear puts at most two teeth in a fibre') is false as soon as a fibre holds more than `g` columns - a fibre of `m` columns meets each class of `g` about `m/g` times, so it holds about `2m/g` teeth". Stopped the distortion route at step S3.
10. Why localisation fails (L274-276): "'the localised `eta < 1` implies no cover of `I`' is FALSE, and no repair of the estimates can rescue it: the hypothesis simply does not imply the conclusion on an interval." Stopped the distortion route at step S2.
11. What `eta_max` is (L279-285): "every gear except 5 and 7 is collapsed, and its term is `2/g + 2/L`, i.e. its own capacity; summed over all gears that is the union bound ... a genuine theorem ... vacuous everywhere."
12. The `A(3)` gaps (L307-312): "'a big gear can join two holes only at an even distance' is true but the reason - the long arc is odd - is not given, and an ODD distance is joinable, by the gear `(3t -+ 1)/2`, which is why distance 5 has to be excluded by name (it is gear 7's long arc)".
13. The overall stopping line (L319-321): "No induction step ... nothing above extends to general `K`."

---

## Document 6: research/proof/spectrum_sum_rule.md (lines 1-614, whole file)

Header: "The spectrum's depletion as a sum rule (branch, prover, 2026-09-05)" (L1). Parent node R3.i (the half-column map), "which died as a route and left one live idea, listed as item 2 of the 'reading as a whole' in `research/proof/dead_branches_reopened_2.md`: **the depletion as a sum rule**" (L3-5).

### a. OBJECTS

1. Machine, openings, gaps, multiplicity function (L36-39): "`M = {5..y}` is the machine, `P = prod_{q in M} q` its period, `O` its openings, `N = |O| = prod (q - 2)`"; "`m_M(v)` is the number of gaps of size `v` per period ('the multiplicity function'); `Spec(M) = {v : m_M(v) > 0}`; `F(M) = max Spec(M)`."
2. Teeth and letters (L40-41): "`T_q = {u_q, -u_q}` with `u_q = 6^{-1} mod q`; letters `a_q = 2u_q`, `b_q = q - 2u_q`, `d_q = 2u_q` as a residue".
3. The autocorrelation count and its local factor (L42-43): "`A_M(v) := #{k mod P : k and k + v both open}`", "`c_q(v) := #{r mod q : r and r + v both open for q} = q - |T_q u (T_q - v)|`".
4. Coupled / uncoupled (L44-45): "`v` is coupled in `M` iff some `q in M` has `q | v` or `v = +- d_q (mod q)`; otherwise uncoupled."
5. Adding a gear (L46-47): "`M' = M + q'`, `P' = P q'`, `q'` copies of `M`'s period, deletion phase `r_j` per copy, each opening of `M` struck in exactly two copies".
6. `J`-run, ends, interiors, span (L48-50).
7. Merge term and run weight (L76-78, L188): "`w(R)` = the number of copies in which every interior of `R` is struck and neither end is"; `Merge_{q'}(v)` the sum of `w(R)` over `J >= 2` runs of span `v`.
8. Survival term and survival share (L202, L229).
9. `rho(v)` (L177, L286): "`rho(v) := m(v)/A(v)`", "the fraction of open pairs at distance `v` that are actually adjacent".
10. Raw depletion `r(v)` (L283-284): "`r(v) = m(v) / median{m(w)}` over coupled neighbours within 4".
11. Depleted size (L8-10, L12-13): "12-128 times rarer than their coupled neighbours"; "the machine's gap spectrum is depleted exactly at twice the twin columns above the machine".
12. Phase hole / span hole (L253-266): an absent size whose runs of that span exist with total weight 0, against one with no run of that span.
13. Twin column `c`, size `2c`, flip rung `q' = 6c - 1` (L104-106, L352-354).
14. First uncoupled size `v_1(y)`, first uncoupled even size `v_e(y)`, first twin column above `y`, `d_0(y)` (L402-410).
15. `y`-rough index (L413-414): "only 2, 3 and primes above `y` divide it".
16. The two-class and three-class systems (L394-398): openings "the survivors of TWO residue classes per gear (`+-u_q`)"; uncoupled sizes "the survivors of THREE (`0, +-d_q`)".
17. The LP polytope (L320-322): "cut out by every identity available: (a), (b), (d), (e), and `0 <= m(v) <= A(v)` at every size".
18. Arithmetic and capacity classes of holes (L277-279).

### b. EXACT LAWS

1. S1 (L501; L156-157): "`sum_v m(v) = prod (q-2)` and `sum_v v m(v) = P`. **9 of 9** machines m5..m31."
2. S2 (L502-503): "`m(v)` even for every `v >= 2`; `m(1)` odd. **7 of 7** machines sieved (= docs/proofs/03 (e), instrument check)."
3. S3 (L504-505): "`m(1) = prod (q-4)`. **7 of 7**. `m(2) = 8 prod_{q>=11}(q-4) = (8/3) m(1)`. **6 of 6** machines containing 5 and 7."
4. S4 (L506-507; L161): "`A(v) = prod_q c_q(v)` for every `v <= F`. **102 of 102** cells (= `depth-sum-identity`, cited)."
5. Values of `c_q(v)` (L163-164): "`q-2` if `q | v`, `q-3` if `v = +-d_q (mod q)`, and `q-4` otherwise -- the chain law read as a count".
6. S5 (L508-509; L169-171): "`A(v) >= prod (q-4)`, with equality iff `v` is uncoupled; `A(1) = prod(q-4)`. Proved; measured at every cell of S4."
7. `v = 1` (L172-174): "**`v = 1` is uncoupled in every machine** ... **every open pair at distance 1 is a gap.**" Status: argued.
8. S6 (L510-511; L175-177): "`rho(1) = rho(2) = 1`. **4 of 4** machines checked directly (m19, m23, m29, m31); proved for all."
9. The recursion (L195-196): "**`m_{M+q'}(v) = c_{q'}(v) . m_M(v) + Merge_{q'}(v)`**"; `w(R) in {0, 1, 2}` (L200). Status: derived; "the recorded `paired-holt-recursion` ... SCRIPT-VERIFIED, prior-art checked 2026-08-23" (L206-207); "Nothing in the derivation above is new." (L210).
10. S7 (L512-513): "`survival_{M+q'}(v) = c_{q'}(v) . m_M(v)`. **137 of 137** (rung, size) cells, `5->7 .. 29->31`".
11. S8 (L514-515): "The recursion reproduces the directly sieved spectrum. **94 of 94** sizes at the six sieve-checkable rungs, **0 error**; at m29 and m31 it reproduces every corpus value, 13 of 13." Gate values at L139-144.
12. S9 (L516; L218-220): "`m_{M+q'}(v) >= (q'-4) m_M(v)` and `Spec(M) subset Spec(M+q')`. **137 of 137** cells."
13. S10 (L517; L221-223): "Every size's first appearance has survival 0. **55 of 55** sizes at m31."
14. Survival/merge split (L229-240): survival share 18.2% (`v = 24`), 32.6% (36), 16.9% (35), 8.6% (37) at 29->31. Status: measured.
15. Merge mass by depth at 29->31 (L248-249): "`J = 2`: 413,380,422; `J = 3`: 7,999,018; `J = 4`: 12,992; `J = 5`: 4. Depth-2 merges carry 98.1%".
16. S11 (L518; L256-268): "Every size absent below `F(M')` is a phase hole, never a span hole. **7 of 7**"; run census 28, 420, 3,276, 2,457, 36,855, 700,245, 2,334,150 "are exactly `A_M(v) = prod c_q(v)` in each case".
17. Absent versus depleted (L271-274): "A size `v <= F(M')` is ABSENT at `M'` iff all `A_M(v)` open pairs of `M` at distance `v` fail the phase test; it is merely DEPLETED when some pass."
18. The `rho` deflation (L292-298, L307-310): raw factors 101.3, 6.9, 36.3, 12.5 become residuals 22.5, 1.3, 8.9, 2.9; "three fall inside the ordinary scatter of the coupled sizes after that division; only `v = 24` at m29 remains an outlier." Status: measured, 4 cells with `m > 0`; coupled control geometric sd 1.92 and 1.97 (L300-301).
19. LP intervals (L324-335): `m(24)` at m29 in `[0, 15,767,400]` against measured 1,180; "Zero is feasible at every one of them" (L337-338). Budget shares "`5.7 x 10^-6` of the count budget and `2.8 x 10^-5` of the length budget at m29" (L340-341). Status: exact LP (HiGHS) at m19, m23, m29, m31.
20. Monotone family (L344-346): "**every identity in which coupling appears at all does so through `c_q(v)`, and `c_q(v)` is MINIMAL for uncoupled `v`.**"
21. Life-cycle table (L356-366): multiplicities of `v = 4, 6, 24, 36, 41` at m5..m31 and `r(4)`, `r(6)`, `r(24)`, `r(36)`.
22. The flip (L370-375): "the flip is worth exactly `1 + 1/(q'-4)` on the survival term and nothing else"; 5.9% at `13 -> 17` for `v = 6`; `68/67`, 1.5% at the twin gear of column 12.
23. Saturation (L380-382): "`A(24)/A(23) = 0.315` and `A(24)/A(25) = 0.3125` at m29 and again to four figures at m31".
24. First appearance against the flip (L383-386): "2 of 4 first appearances coincide with the flip and 2 do not."
25. S12 (L519-520; L402-405): "The first uncoupled even size of `{5..y}` is twice a twin column above `y` and lies below `y^2/3`. **2,260 of 2,260** prime rungs `5..19997`."
26. First-uncoupled statistics (L406-410): "`v_e(y)/y` lies in `[0.335, 2.244]` with median 2.020"; "`v_1(y)` is even at only **374 of 2,260** rungs"; "`v_e(y) = 2 d_0(y)` ... at only **25 of 2,260** rungs".
27. Index sequence (L413-416): "the measured sequence is exactly the 3-smooth twin columns `c = 2, 3, 12, 18, 72, 192, 432`; past `y` the index is prime, `c = 5023, 10357, 20123` at `y = 4999, 9973, 19997`."
28. The equivalence (L418-419): "**an uncoupled even size below `y^2/3` exists <=> a twin column with a `y`-rough index sits in the window.** That implies the root and is not implied by it."
29. Parent's facts cited (L6-10): H6, "5,505 of 5,505 cells"; depletion "10 of 10 cells".

### c. UNEXPLAINED REGULARITIES

1. `v = 24` at m29 "remains an outlier" after the pool is divided out (L294, L309-310): residual factor 22.5, percentile 2.6. No mechanism given.
2. Every hole is a phase hole with total weight 0 across 28 to 2,334,150 runs (L256-266). The pool size is explained by `A_M(v)`; why every pair of the pool fails the phase test is not explained.
3. `r(4)` and `r(6)` "settle at 0.56-0.60 and stay there for five rungs" (L376-377; values L359, L361). No mechanism for the level.
4. `v_e(y)/y` median 2.020, "the first even uncoupled size sits around `2y`" (L406-407). No mechanism given.
5. `v_1(y) < y^2/3` at 2,260 of 2,260 rungs and the twin half-column at 2,260 of 2,260 (L402-405). Measured; the document names the covering statement behind it as the residual (L537-541).
6. Depth-2 merges carry 98.1% of what the rung creates (L248-249). No mechanism given.
7. "Merge dominance is a function of how rare and how large a size is, not of coupling." (L244). Stated from six cells; no mechanism.
8. `v = 6` "recovered from `r = 0.18` to `r = 0.67` at `11 -> 13`, one rung BEFORE its flip, while still uncoupled, and by merges alone" (L374-375). No mechanism given.
9. `v_1(y)` is odd at 1,886 of 2,260 rungs (L408-409); "an odd uncoupled size encodes a quarter-column prime". Named only.

### d. OWNER'S WORDS

none attributed to the human. The branch cites "item 2 of the 'reading as a whole'" of a parent file (L4-5) and numbers its sections by brief items (items 1 to 5: L149, L183, L225, L251, L318, L350, L388).

### e. CLOSINGS

Section 8, "Dead ends, each with its refuting instance" (L592-614):

1. D1, "An identity on `m` forces depleted sizes to exist." (L594-598). Class (i): "at m29 the polytope ... contains a point with `m(24) = 0` and another with `m(24) = 15,767,400`."
2. D2, "Being uncoupled makes a size rare." (L599-602). Class (i): "`v = 1` is uncoupled at every machine and has `rho(1) = 1`, the maximum."
3. D3, "The spectrum flips when the machine acquires the column." (L603-606). Class (i): "`v = 6` went from `r = 0.18` to `r = 0.67` at `11 -> 13`, one rung before its flip and while still uncoupled".
4. D4, "An uncoupled size is absent because no run of that span exists." (L607-608). Class (i): "7 of 7 holes have `A_M(v) > 0` runs of the right span (28 to 2,334,150 of them) with total phase weight 0."
5. D5, "The merge term is where uncoupling bites." (L609-610). Class (i): "at `29 -> 31` the merge share is 81.8% at the uncoupled `v = 24` and 91.4% at the coupled `v = 37`."
6. D6, "Forcing depletion is a route to the root." (L611-614). "Dead by strengthening". Class (iii): "it is the root's own covering problem with three residue classes per gear instead of two"; L538-541: "a Jacobsthal-type statement one class higher, on a set thinner by `prod (q-3)/(q-2)` ... Recorded as the reason the route is dead, not as an open lemma." Data attached: "coincides with the first twin column at only 25 of 2,260 rungs".

Other closings:

7. The recursion as a finding (L206-210, L559-562). Class (iii), prior art inside the repo: "**PRIOR ART, and the sub-question is stopped here.** This is the recorded `paired-holt-recursion` ... Nothing in the derivation above is new."
8. Identity (f) (L179-181). Class (iii): "*(Prior art, one line, then stopped: identity (f) is the recorded `depth-sum-identity`, i.e. Holt arXiv:2502.20470 Corollary 1 ...; used here as an instrument, not claimed.)*"
9. The sum-rule route (L348, L553-558): "P8 is confirmed and the sum-rule route is dead." Class (i) (the LP witness of D1) with the stated reason "the family is monotone in the wrong direction".
10. P6 "refuted in its intent" (L242-246). Class (i): "the coupled controls 35 and 37 have merge shares of 83.1% and 91.4%."
11. The parent's closing recalled (L3-4): node R3.i "died as a route".
12. Stop rules by citation (L115-117).

### f. LOOSE ENDS

1. The three-class covering statement (L537-541): "To force depletion one would have to show that the three-class system `{0, +-d_q : q <= y}` fails to cover `[2, y^2/3]`." "Recorded as the reason the route is dead, not as an open lemma."
2. `v = 24` at m29, the one outlier after the deflation (L309-310): no follow-up.
3. Odd uncoupled sizes (L408-409): "an odd uncoupled size encodes a quarter-column prime, not a twin column". Not pursued.
4. Why all `A_M(v)` pairs fail the phase test at a hole (L271-274): characterised, not explained.
5. "merges ... need a run of the right span and a phase, and runs of every span below `F_2` exist in abundance" (L433-434). The phase condition is not examined further.
6. Filing instructions (L543-549): S5 and the `rho` deflation "belong beside `half_column.md` 2.3-2.4, which they explain and correct"; S11 "belongs beside the recorded spectrum holes"; S9 and S10 "belong beside `paired-holt-recursion`". The document does not say they were filed.
7. The hole census covers rungs `7->11 .. 23->29` (L132); the sizes absent at m31, `{54, 56, 57}` (L142), are not in the phase-hole table (L256-264).
8. The plateau of `r(4)`, `r(6)` and the `2y` location of `v_e` (L376-377, L406-407): no follow-up.
9. "Parity (c) is a congruence, not a face; it moves an endpoint by at most 1." (L322). Left out of the LP.

### g. CONSTRUCTION ARGUMENTS

1. The opening argument (L12-18): "If twins were finite then for `y > Y` no even `y`-rough size below `y^2/3` would be depleted ... If some identity can only be satisfied with depleted sizes present, the identity forces twin columns above every `y`". Stopped at L337: "**The identities pin down nothing at an uncoupled size.**"
2. Survival coefficient (L56-60): "An old gap of size `v` survives as a gap of `M'` in exactly those copies where NEITHER of its two end openings is struck by `q'`; each end is struck in exactly two copies, and the two pairs of copies overlap by 2, 1 or 0 according to the chain law ... So the survival count is `q' - 4 + overlap = c_{q'}(v)`". Stopped at L206: "**PRIOR ART, and the sub-question is stopped here.**"
3. Coefficient too small (L61-64): "the ratio to a coupled neighbour's coefficient is at most `(q'-2)/(q'-4)`, which is `<= 5/3` for `q' >= 7` -- far too small to produce a factor of 12-128, so the depletion must live in `Merge`." Stopped at L242-244: "**refuted in its intent** ... Merge dominance is a function of how rare and how large a size is, not of coupling."
4. Merge weights (L186-200): "A run of `J >= 1` consecutive gaps ... is a single gap of `M'` in copy `r` iff every interior `x_1..x_{J-1}` is struck by `q'` in that copy and neither end is"; "For `J >= 2` the interiors must lie in `{r, r+d}` for a common `r`, so there are at most two candidate phases ... `w(R) in {0, 1, 2}`." Complete.
5. The floor (L169-171): "Immediate from `c_q(v) in {q-4, q-3, q-2}`. The uncoupled sizes are exactly the distances with the SMALLEST possible number of open pairs". Complete.
6. `v = 1` uncoupled (L172): "`1 = +-d_q (mod q)` would force `q | 4` or `q | 8`". Complete as written.
7. `m(2) = A(2)` (L175-176): "because gear 5 alone forbids three consecutive openings, so no pair at distance 2 has an opening between it." Complete.
8. No size lost; every size born a merge (L218-222): "`m_{M'}(v) >= (q'-4) m_M(v) >= m_M(v)`"; "Its first appearance has `survival = 0` by definition, so the spectrum is built entirely by the merge term and merely propagated by the coefficient". Complete.
9. Run census is the pair count (L267-268): "since a run of span `v` is a pair of openings at distance `v`." Complete.
10. Pool, not likelihood (L313-316): "Uncoupledness shrinks the POOL of candidate pairs, by `prod (q-3)/(q-4)` or `prod (q-2)/(q-4)` over the coupling gears; it does not by itself make a pair less likely to be adjacent." Stopped at the outlier `v = 24` at m29 (L309-310).
11. Monotone in the wrong direction (L344-348): "It can certify that an uncoupled size is rare and it can cap it; no combination of upper caps and two global sums can force a size to be present." Stopped at L348: "the sum-rule route is dead."
12. The flip (L372-379): "the flip is worth exactly `1 + 1/(q'-4)` on the survival term and nothing else"; "by the fibre theorem a size can be the short letter of at most the two gears of its own column, so the total lift available is `prod (q-3)/(q-4)` over those two gears." Complete.
13. Saturation (L380-382): "a new gear coupling neither size changes nothing. The identity part of the depletion is a bounded constant in `y`, not a growing one."
14. Two systems (L390-398): "`v` is uncoupled in `{5..y}` iff `v` avoids the three residues `{0, +d_q, -d_q}` modulo every gear `q <= y` ... It is the same covering question with one more class per gear, on a strictly thinner set." Stopped at L537-541: "a Jacobsthal-type statement one class higher ... Recorded as the reason the route is dead, not as an open lemma."
15. Rough index (L412-415): "its INDEX `c` must itself be `y`-rough ... While `c < y` that forces `c` to be 3-smooth". Complete.
16. Mechanism 1 (L431-434): "it propagates a spectrum, it never creates one. Everything a spectrum contains was made by merges ..., and merges are indifferent to coupling: they need a run of the right span and a phase". Stopped there.

---

## Document 7: research/proof/spiral.md (lines 1-828, whole file)

Header: "The spiral and the primorial spiral (owner's find, 2026-09-13; formalised the same day; the primorial spiral named 2026-09-14)" (L1).

### a. OBJECTS

1. The spiral (L5-8): "Machine q, gears the primes up to q. Odd gears descending: g_1 = q, g_2 = p', ..., g_r = 3. The spiral is the walk from home (-1, 1) with one flip per odd gear, in that order, each about the axis one period of the mirror {2, g_i} from the current column (axis = current centre + d_i · 2 g_i), the direction d_i alternating: up, down, up, ... (d_i = (-1)^(i+1))."
2. Endpoint and alternating sum (L11-15): "E(q) = -1 + 4 A(q), A(q) = g_1 - g_2 + g_3 - ... ± g_r".
3. Carried gears (L16-17, L31): "the endpoint is open to every gear dividing A(q) (it sees such a gear as home does)".
4. The window (L26): "measured above q, proved below q²".
5. The {2, 3, g} spiral (L64-65): "gears 5 .. q descending, each step with the mirror {2, 3, g}, moving 12 d g; endpoint E3 = -1 + 12 A5".
6. Variants by order, gear set and base (L80-95): "Endpoint E = -1 + 2 P_base A, A the alternating sum of the spiral's gears in the chosen order."
7. Stacking (L97-98): "stages with bases {2}, {2,3}, {2,3,5}, ... while the base's product stays below q; the endpoint is the sum of the stage moves".
8. The primorial spiral (L129-132, L151-152): "the base is every lower gear whose running product stays at most q/2 ...; the spiral runs over the remaining gears, descending, each step with the mirror {base, g}, directions alternating; endpoint E = -1 + 2 P A".
9. Base flip (L155-157): "flips about the base mirror land at E + 2kP and E - 2kP, all open to the base by construction."
10. The final step / phase 2 (L177): "The final step {3, h} from the spiral's landing E lands at L = E + 6h (up) or E - 6h (down)"; forbidden classes of h per gear (L181); passing h.
11. The killer map (L204-208): each landing "either passes (a twin) or is charged to the one field that strikes it: higher:g with g the smallest gear factor of the struck member, the member (left L or right L + 2) and the order j of the composite."
12. Fields named (L211-225): higher:g ("g times the survivors of the gears below g, kernel FieldsC"), the multiples field of g, the square field.
13. The sub-machine (L236): "gears up to sqrt q".
14. Gear roles on the high-gear line (L270-273): "base (2, 3, and the gears with primorial at most q/2; classes fixed, = column h), sub non-base (from the next prime to sqrt q; classes depend on E and direction), high (above sqrt q; strike only as g | L or g | L + 2, order 2 or 3)". Band gear (L288): "non-base, up to sqrt q".
15. Column h (L266): "column h = (6h - 1, 6h + 1)".
16. Field type (L321-325): "(g, member, order j) = the t of the class at which c is a product of j - 1 primes all at least g"; "one class of h, one cofactor line, one factor shape of c".
17. Teeth on the h-line (L388-390, L477-479): positions "a_g + g t and b_g + g t".
18. The own gear (L426): "h strikes its own landing E + 6h iff h | E (left) or h | E + 2 (right)".
19. Type spirals (L521-531, L555-558, L567-568): all, coltwin ("gears whose own column is a twin"), sqin ("only gears above sqrt q"), sqout ("only gears at most sqrt q above the base"), twinmem, solo; left / right gears, leftsq, rightsq, lefthi, righthi, twinL, twinR; groups open, by5, by7, by57.
20. The sub-machine's own primorial spiral and the sub-window (L550-551): "base_s with product at most sqrt(q)/2, gears up to sqrt q"; "the sub-window (sqrt q, q]".
21. Levels (L572-575): "b_0 = q, b_1 = floor sqrt q, b_2 = floor sqrt b_1 while at least 5; level k has base_k = the lowest gears with product at most b_k/2, always holding 2 and 3 ..., and gears in (b_{k+1}, b_k] outside base_k."
22. The primorial descent (L609-613): "from home flip up on q# (one period), then down on q#/q with k_1 periods, on q#/(q q') with k_2, ..., stopping at the first primorial P_s above q/2 ... The landing is 2 t P_s - 1 with t chosen by the periods".
23. The t-line and its teeth (L622-623, L698): "t_0 = (2 P_s)^{-1} mod g"; column t "is the pair (2 t P_s - 1, 2 t P_s + 1)" (L722-723).
24. The t-line grid (L662-664): "rows = gears above the base, columns = t, L/R where the gear divides the left/right member; the twin columns are the unpainted ones".
25. First gap and reach of a primorial (L702-704): "P_s serves the machines 2 P_prev <= q < 2 P_s; at the smallest, q_min, the reach on the t-line is (q_min^2 - 1)/(2 P_s)".
26. The one-mirror stack (L743-745): "Layer g = the sieve of base + {g} on the slot line from the origin to its landing 2 P g - 1 (mirrored once about P g ...). Stack = layers over each other; hole = slot no layer marks; true hole = twin." Span 0 (L747): "window start to the first landing".
27. The stack locator (L769-771): "walks the slots upward from q and stops at the first slot no layer marks".
28. Slip, three readings: step slip (L788-790) "the signed overshoot of its move d_i = +-2 P g_i past whole cycles of another gear", summed as S_A, S_B, S_C; "Slip = the difference between the products of two gear sets" (L800); "cycle slip = the difference of two periods ...; machine slip = a period mod a new gear" (L813-815, docs/handover.md 0.3).

### b. EXACT LAWS

Kernel (Lean) statements, as named in the document:

1. "One step moves the column by 4 d_i g_i. PROVED [MirrorWalkSpiral.spiral_step]" (L10).
2. Closed form `E(q) = -1 + 4 A(q)`. "PROVED [spiral_eq, spiral_home]" (L11-15).
3. Endpoint open to every gear dividing A(q). "PROVED [spiralEnd_open_of_dvd]" (L16-17).
4. "It never overshoots: A(q) ≤ q, so E(q) < 4q ≤ q² for q ≥ 5. PROVED [altSum_le_head, spiralEnd_lt]" (L18-19).
5. Primorial spiral ceiling (L134-135): "A <= q (altSum_le_head) and P <= q/2 give E < q^2." Proved.
6. The landing law (L179-182): "(MirrorWalk.struck_flip_iff): g strikes L iff 6h = -E or -(E + 2) (mod g) for the up flip, 6h = E or E + 2 (mod g) for the down flip. So each gear forbids exactly two residue classes of h". Checked "at every machine 11 to 199 ... 0 mismatches" (L183-185).
7. MirrorWalkColumn.lean (L260-269): "round 51, built, 0 sorries, standard axioms": base_strikes_up_iff, base_strikes_down_iff, landing_open_base_iff, primorialEnd_modEq. "E = -1 modulo P"; "The landing IS column h"; "a base gear strikes the landing iff it strikes column h"; checked machines 11 to 2000, "0 mismatches".
8. MirrorWalkFieldType.lean, order 2 (L340-347): "built, 0 sorries, standard axioms": left_class_iff, left_member_on_line, left_order_two_iff, cofactor_taken_by_iff, order_two_excludes_smaller.
9. Order 3 (L354-358): left_order_three_iff, quotient_on_line: "order 3 of g = for some p_1 >= g, the order-2 shape on the quotient line".
10. Right member, down step, high gear (L369-376, L383): right_class_iff, right_member_on_line, down_class_iff, down_member_on_line, high_gear_no_order_four ("g^4 <= g c <= q^2 < g^4"). "All built, 0 sorries, standard axioms."
11. Pair (5, 7) (L398-401): teeth_five, teeth_seven, pair_five_seven: "column h open to both iff h avoids 1, 4 mod 5 and 1, 6 mod 7: fifteen classes mod 35, the same at every machine with 5 and 7 in the base".
12. own_landing_iff (L418-419, L426-427): "built, 0 sorries".
13. triple_five_seven_iff (L435-437): "built, 0 sorries".
14. tooth_unique, tooth_at_most_two (L463-465): "built, 0 sorries".
15. MirrorWalkDescent.lean (L633-639): "round 54, built, 0 sorries, standard axioms": descentEnd_eq, descentEnd_form, descent_open_base, descent_strikes_iff, descent_in_window.
16. descent_teeth_symmetric, descent_reflect (L659-661); descent_gap, descent_gap_one (L685-687): "the gap between a gear's two teeth is the inverse of P_s modulo g". "Built, 0 sorries."
17. section_twin_of_unstruck (L772-773): "a slot below q^2 that no gear up to q strikes is a twin prime pair".
18. FieldsC (L214, L223-224): "the higher:g field is g times the survivors of the gears below g".

Measured statements:

19. The spiral lands above q (L20-22): "E(q) between 1.40 q and 2.71 q, mean 2.003 q, machines 5 to 20000. This is A(q) > (q + 1)/4 ... MEASURED, not proved."
20. Column class (L27-28): "E mod 6 is 1, 3 or 5 in equal shares (759, 753, 748 of 2260 machines)".
21. Carried gears (L31-32): "on average 1.6 per machine (q = 7: 5; q = 13: 7; q = 17: 5; q = 5, 11, 19: none)".
22. Distance to the nearest twin (L33-34): "within 6 at every machine to 29, then 7 of 15 to 100, 47 of 143 to 1000, 113 of 501 to 5000; median 14, largest 100 to 5000."
23. Endpoints (L37-38): "q = 5: 7; 7: 19; 11: 23; 13: 27; 17: 39; 19: 35; 23: 55; 29: 59 (a twin); 31: 63; 37: 83."
24. Strike rates at E (L56-60): ten gears listed against 2/h, e.g. "5: 0.380 vs 0.400"; "E is itself a twin at 22 of 666 machines"; machines 7 to 5000.
25. The {2, 3, g} spiral (L65-70): "E3 lies between 3.3 q and 9.7 q (mean 6.0 q), inside the window; E3 = 5 mod 6 always"; "a twin inside the window at 60 of 666 machines".
26. Variant table (L83-95), 235 machines 11 to 1500: descending inside 235 of 235; ascending 117; by tooth 81; tooth + gear 109; striking order 95; random 560 of 1175; gears below sqrt q 0; base {2,3,g} descending 235 of 235 with E a twin at 32.
27. Stacking (L98-100): "E/q mean 219 (5.6..306), a twin at 3 of 299 machines, carried gears 1.34".
28. Base = all gears below sqrt q (L119): "inside the window 9 of 299, twins among those 3".
29. Alternating-start stacking (L121): "inside the window at 36 of 299 ..., a twin at 2, carried gears 1.32".
30. Base {2,3,5} (L123): "inside the window at 658 of 665 ...; E a twin at 65 of the 658, rate 0.099, against 0.102 for a random slot column open to 5"; "base {2}: 2q, twin rate 0.033; base {2,3}: 6q, rate 0.090".
31. Base {2,3,5,7} (L125): "inside the window at 622 of 665, the first at q = 181 ...; E a twin at 67 of the 622, rate 0.108, against 0.116".
32. The primorial spiral (L134-142): "Inside the window at every machine 11 to 20000 (2258 of 2258)"; "The lower end (E > q) is measured; the landing sits at 0.20 q^2 on average, at most 0.56 q^2"; base sizes "1 gear at q = 11; 2 from 13; 3 from 61; 4 from 421; 5 from 4621"; "E a twin at 205 of 2258 (0.091) ...; nearest twin median 42 away, largest 768; gears carried beyond the base 1.17 per machine."
33. Base flips (L159-162): "A twin at E itself or one base flip away: 546 of 2258. Within three base flips: 1062. Every machine reaches a twin within 400 base flips (largest needed 34)"; "median 4, mean 5.5. First hit up 1077, down 976, at E 205".
34. Stacking the spiral and the primorial spiral (L170): spiral alone twin at 68; primorial spiral alone twin at 205; spiral then primorial twin at 29; primorial then spiral (down) inside at 2257 with 24 twins.
35. Final step with the plain spiral's E (L198-199): "98 of 100 machines to 569 have a passing h with the mirror {3, h}; the two exceptions have passing subsets of other shapes".
36. Killer map, machines 11 to 2000 (L210-219): "Candidates 86,396; pass 3,639; kills 82,757"; kills by field (higher:5 42,041 ... higher:37 691); by order "2: 34,924; 3: 32,439; 4: 12,483; 5: 2,554; 6: 324; 7: 33 ... orders above 7 never appear"; "Left and right members struck equally (41,509 and 41,248). The square field never strikes a landing (0 of 82,757)".
37. Phase 2 stage totals (L235-240): "in reach 86,396; left by higher:5 44,355; left by higher:5 and higher:7 29,771; left by every gear of the sub-machine ... 13,334; left by every gear up to q (twins) 3,639"; "A passing gear exists at every machine except 11."
38. After the sub-machine (L241-244): "order 2 ... in 9,139 cases, order 3 ... in 556, never higher."
39. Totals with the column reading (L274-277): "in reach 86,396; column h open to the base 30,710; left by the whole sub-machine 13,382; pass 3,639. High gears whose own column is a twin prime pair: 8,825, of which 1,076 pass".
40. Band residues (L291-295): "E mod g takes every residue, with no shape" (counts for g = 11, 13, 17); "E itself is struck by g in about 2 of g cases (11: 53 of 273; 13: 40 of 264; 17: 23 of 242)".
41. Pair (5, 7) measured (L402-405): "the high gears the pair leaves occupy exactly the classes 2, 3, 12, 17, 18, 23, 32, 33 mod 35 at all three machines" (q = 499, 997, 1999).
42. Third and fourth pairs (L411, L420-425): pair (11, 13) at q = 499 "leaves 58 of the high gears in reach, spread over 51 classes mod 143"; "Same E mod 13 gives the same teeth, whatever the machine."
43. Triple (L438-442): q = 499 leaves 26 high gears, "6 twins among them (37, 47, 173, 227, 313, 467)"; q = 997 leaves 41; q = 1999 leaves 76.
44. One gear at a time, q = 499 (L447-456): 87 in reach; 44, 31, 26, 20, 16, 15 remain after gears 5, 7, 11, 13, 17, 19; "passing gears: 37, 47, 173, 227, 313, 467."
45. Approach A (L511-519): "Candidates 86,396 become 30,710"; "Drops 320 more: 30,390"; band takes 17,158, high takes 9,593, "3,639 pass"; "Among survivors whose own column is a twin (8,703), 1,076 pass."
46. Approach B (L523-531), in window / landing a twin / passing final step: all 299 / 39 / 298; coltwin 299 / 62 / 298; sqin 299 / 42 / 299; sqout 292 of 295 / 135 of 295 / 295 of 295; twinmem 299 / 32 / 298; solo 295 / 43 / 293.
47. More constructions (L544-558): "only descending order with the first flip up keeps the landing in the window, for every gear set"; "sqin then sqout with the second flip down returns exactly the primorial spiral's E"; sub-machine's own primorial spiral "lands in the sub-window (sqrt q, q] at 297 of 299 and ON A TWIN at 112 of 299", final step passes at 276; left gears 299 / 52 / 297; right 299 / 36 / 298; leftsq 270 / 39 / 281 of 281; rightsq 287 / 79 / 288 of 288.
48. Groups and levels (L567-583): open 286 / 46 / 286, by5 286 / 42 / 286, by7 222 / 22 / 222, by57 222 / 40 / 222; "Level 2 ... lands at 59 or 23, twins"; level 1 "in the sub-window ... at 288 of 294, itself a twin at 99 of 294, passing final step at all 294"; level 0 "in the window 299 of 299, twin 25, passing final step at ALL 299, 11 included".
49. One level down (L589-601): A "passes at 292 of 294. The two failures, 29 and 31"; B "landing in the window 292 of 294, itself a twin 9, passing final step at all 294"; C "passes at all 294".
50. Primorial descent (L614-625): "A twin among the landings at all 299 machines 11 to 2000"; at q = 499, 997, 1999 "the failing t and their striking gears are the same list at all three machines"; "a gear g outside the base strikes 2 t P_s - 1 iff t = (2 P_s)^{-1} (mod g) and 2 t P_s + 1 iff t = -(2 P_s)^{-1} (mod g)".
51. Teeth on the t-line (L643-655): standing t at P_s = 210 (t = 1..60): 1, 8, 14, 15, 18, 21, 22, 25, 43, 52; at P_s = 2310 (t = 1..100): 20 standing t listed; "right tooth = -(left tooth) mod g".
52. Grid facts (L673-681): "Each row is a stripe of period g with two marks per period, L at t_0 and R at -t_0"; "gears with P_s = 1 (mod g) have the two teeth adjacent"; "The whole picture for a given P_s serves every machine q with q/2 < P_s <= q^2/2".
53. First gaps (L705-715): first gap t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 at P_s = 30, 210, 2310, 30030, 510510, 9699690, 223092870, 6469693230, 200560490130, 7420738134810; "The first gap sits at t <= 12 at every primorial to 37#".
54. Small t (L723-737): "Below the first gap every painting gear has its tooth exactly at t"; "the stripes (periodic teeth) only begin to matter once t passes the smallest gear above the base ..., which is beyond the first gap at every primorial to 31#."
55. One-mirror stack (L746-762): "a hole is a twin as long as every layer is still active"; span 0 holes = twins "spiral: 4567 of 4567; {2,3,5,7}: 6205 of 6205"; spiral base span 0 "holds a twin at 75 of 75 sampled machines; checked at every machine 11 to 5000 it fails at 27"; true-hole share by span; twin-gear spans "18309 of 314116 slots against 239792 of 4421249".
56. Stack locator (L774-778): "Every machine 11 to 5000 (665): a twin located at all 665. Slots walked: 5 at the median, 29 at most."
57. Step-slip run (L792-795): "E itself: twin at 39 of 299. E + S_A 17, E - S_A 18, E + 6 S_A 22, E - 6 S_A 26; S_B variants 23, 26, 20, 21; S_C variants 18, 29, 18, 13".
58. Mirror-size slip run (L801-807): at q = 31 mirrors 186, 174, 138, 114, 102, 78, 66, 42, 30, slips 12, 36, 24, 12, 24, 12, 24, 12; "the landing itself 39; landing + sum 29; landing - sum 48 of 182 in the window; landing + signed sum 39; landing - signed sum 35; ..."; "The plain sum of consecutive slips is the first mirror minus the last".
59. Machine-slip run (L818-827): four readings with their counts; "The columns at twice the sum reach 50 and 51 for two readings; everything else is at or below the landing's own rate."

### c. UNEXPLAINED REGULARITIES

1. `A(q) > (q + 1)/4` at every machine 5 to 20000 (L20-22): "MEASURED, not proved."
2. The primorial spiral's lower end (L134-136): inside the window at 2258 of 2258; "The lower end (E > q) is measured".
3. "A passing gear exists at every machine except 11." (L239-240; L518 "A passing h exists at every machine but 11"), machines 11 to 2000. No mechanism; the document calls the general form "the open statement" (L228).
4. The sqin spiral (L526-527, L547): "a passing final step at EVERY machine, 11 included"; "299 / 42 / 299, no failure".
5. The small-gear spirals (L559-562): "every set of gears at most sqrt q (sqout, leftsq, rightsq) gives a passing final step at every machine where the set is nonempty"; their landings "are twins themselves far more often (sqout 135, rightsq 79 of 288, sub-machine 112 of 299)". The low landing is explained (L529-530); the pass at every machine and the twin landings have no mechanism given.
6. Groups (L570): "Every group passes wherever it exists."
7. Levels (L576-581): "Level 2 ... lands at 59 or 23, twins"; level 1 passing at all 294; level 0 "passing final step at ALL 299, 11 included".
8. C of the one-level-down section (L598-601): the step E_1 + 6h "passes at all 294"; "the sub-machine's landing plus one flip with a high gear reaches a twin of the machine's window at every machine tested."
9. The primorial descent (L614): "A twin among the landings at all 299 machines 11 to 2000."
10. The first gap (L715-718): "The first gap sits at t <= 12 at every primorial to 37# ... the gap's existence is the open item."
11. The stack locator (L774): "a twin located at all 665. Slots walked: 5 at the median, 29 at most."
12. Span 0 (L755-758, L763-765): holds a twin at every machine 11 to 5000 except 27 machines "just below 2 P_s, where span 0 is short or empty".
13. "Carried gears stay near one per machine in every variant" (L113-114); reason offered at L61-62: "A modulo h is the alternating sum of the other gears, which h sees as a random residue."
14. "Left and right members struck equally (41,509 and 41,248)" (L218). No mechanism given.
15. Distance from the plain spiral's endpoint to the nearest twin "within 6 at every machine to 29" (L33). No mechanism given.

### d. OWNER'S WORDS

Every place the document attributes something to the owner, in document order.

1. L1: "(owner's find, 2026-09-13; formalised the same day ...)". The spiral itself. Followed through: kernel "proofs/MirrorWalkSpiral.lean (round 49)" (L48); closed form and ceiling proved (L10-19); lower end measured (L20-22).
2. L29-30: "The closing flip of 2 or 3 the owner used moves it onto a slot." Followed through as the {2, 3, g} spiral (L64-70) and the final step {3, h} (L177).
3. L52-54: "Owner: stepping through every gear may pick up and rule out residues, placing the endpoint in a specific position relative to all the residues; and try the spiral with 2 and 3 in every step." Followed through, machines 7 to 5000 (666). What happened: "Every gear strikes the endpoint at its ordinary rate ... The spiral rules out nothing by residue" (L59-60); {2, 3, g} spiral: "E3 = 5 mod 6 always", twin at 60 of 666 (L66-68); "Passing through every gear leaves no residue trace beyond the gears that divide the sum." (L74-75).
4. L77: "Orders, gear sets, bases and stacking (owner's ideas, tested separately; 2026-09-13)". Followed through (table L83-95, stacking L97-100). What happened: "the spiral as first found (descending, base {2} or {2,3}, all gears) is the one with a proved landing zone; the others lose the landing before they could gain anything." (L116-117).
5. L119: "Base = all gears below sqrt q (owner's correction, 2026-09-13)". Followed through. What happened: "inside the window 9 of 299, twins among those 3. The base below sqrt q is the carry-cap wall in spiral form: its product must stay below q^2 / 2, and the primorial of sqrt q does not."
6. L121: "Stacking with the initial direction alternating per layer (owner, 2026-09-14)". Followed through. What happened: "inside the window at 36 of 299 ..., a twin at 2 ... The alternation cancels the layers' moves against each other and pushes the endpoint below zero at most machines ... No carry accumulation in any version."
7. L123: "Base {2,3,5} (owner, 2026-09-14)". Followed through. What happened: "inside the window at 658 of 665 ...; E a twin at 65 of the 658, rate 0.099, against 0.102 ... Each base buys exactly its own gears' factor in the twin rate and moves the landing up by the base's product."
8. L125: "Base {2,3,5,7} (owner, 2026-09-14)". Followed through. What happened: "inside the window at 622 of 665 ...; E a twin at 67 of the 622, rate 0.108, against 0.116 ... The base is carried and nothing more".
9. L127-132: "The primorial spiral (owner's rule, 2026-09-14; named 2026-09-14)". "Rule: the base is every lower gear whose running product stays at most q/2 ...". Followed through, machines 11 to 20000. What happened: "Inside the window at every machine ... (2258 of 2258)"; upper end proved, lower end measured; "E a twin at 205 of 2258 (0.091)"; "It is the spiral in its strongest exact form; the gears above the base still meet its endpoint at their own rate." (L146-147).
10. L154-155: "Owner's suspicion: the jump from the endpoint to a twin is a flip about the base's own mirror (2, 3, ... whatever the base is), up or down." Tested, machines 11 to 20000. What happened: "A twin at E itself or one base flip away: 546 of 2258 ... Smallest number of base flips to a twin: median 4, mean 5.5 ... So one base flip is not the rule." (L159-164).
11. L170: "Stacking the spiral and the primorial spiral (owner, 2026-09-14)". Followed through. What happened: spiral then primorial spiral "a twin at 29"; "Stacking loses the base ... The primorial spiral alone is strictly better than any stack containing it."
12. L172-175: "Phase 2 as residue avoidance (owner, 2026-09-14)". "Owner: the high gear's period must be an open residue and get lucky with the composite killers; if we know the killers we pick an upper gear that is not one." Followed through: "Made exact" (L175-193), two forbidden classes of h per gear, "0 mismatches" at machines 11 to 199. What happened: "whether some high gear in reach always passes is the second-sieve statement (measured: 98 of 100 machines to 569 ...)" (L197-199).
13. L201-204: "The forbidden classes as fields (owner, 2026-09-14)". "Owner: the forbidden values have the known, proved shape of each field type (squares, products of j gears, ...); link the residue test to those findings." Followed through: "Done as a killer map" (L204-219). What happened: "The link, exact: the two forbidden classes of h modulo g are the trace of the multiples field of g on the landing family {E +- 6h}" (L221-222); "What they do not give is a reason the traces of all the fields on the high-gear line never cover it, which is the open statement." (L227-228).
14. L311-314: "Each field type of the band as its own object (owner, 2026-09-14)". "Owner: the band is an aggregate with conditional members; solve each field type in it, not the band as one object." Followed through (L317-335): "each field type is: one class of h, one cofactor line, one factor shape of c."
15. L339: "Owner: I group fields and get stuck on the group. So one type at a time." Followed through: kernel MirrorWalkFieldType.lean, type (g, left member, order 2) (L340-350), then order 3 (L352-365), right member, down step, high gear (L367-383), then pairs (L385-431), a triple (L433-442), one gear at a time (L444-459), teeth as positions (L461-502). What happened: "So at one machine the whole test is a list of positions from E ... Nothing implicit remains at a given machine." (L500-502).
16. L504-508: "Approaches A and B by field type (owner, 2026-09-14)". "Owner: the crux is the residues carried across the flip; know which field types can bite at the mirrored position from the mirror size and the carried residues; (A) exclude the dangerous types at the final step and pick a safe axis; (B) build the spiral from gears of one type." Followed through. A: "The type rules alone do not pick the axis; the E-placed gears still decide." (L518-519). B: "Two leads from B: the sqin spiral ... has a passing final step at every machine tested including 11; the sqout spiral ... lands on a twin itself at 135 of 295 machines and low in the window." (L535-537).
17. L539: "More spiral constructions by type (owner: keep trying; 2026-09-14)". Followed through (L541-562). What happened: "Standing: every set of gears at most sqrt q (sqout, leftsq, rightsq) gives a passing final step at every machine where the set is nonempty; sqin does the same over the whole range."
18. L585: "The final step one level down; sqout at level 0 (owner: both; 2026-09-14)". Followed through (L587-601): A passes at 292 of 294; B passing at all 294; C passes at all 294.
19. L603-607: "The primorial descent (owner, 2026-09-14)". "Owner: a walk that carries all residues from an open pair (the primorial does) but converges in the window: from the first pair flip on the machine's primorial, then flip back on partial primorials (without q, without q - 1, ...) one or more times." Followed through: built (L609-629), kernel round 54 (L633-639), t-line grids (L641-698), first gaps (L700-718), small t (L720-737). What happened: "A twin among the landings at all 299 machines 11 to 2000"; "What remains is the same statement in its cleanest dress" (L626); "Exact statement, no landing in it; the gap's existence is the open item." (L718).
20. L739: "The one-mirror stack across machine sizes and base sets (owner, 2026-09-15)". Followed through (L741-765). What happened: "Standing: the part of the stack most consistent in twin appearance is span 0 ...; it holds a twin at every machine except those just below 2 P_s, where it is too short."
21. L767: "The stack locator (owner, 2026-09-15: can we build a locator)". Followed through: built; "a twin located at all 665". What happened: "that it finds anything is the statement that span 0 holds a hole ...: the window statement itself. It is also a scan, slot by slot, which is what the owner ruled out as a mechanism on 2026-09-13 (the repair walk)." (L779-783).
22. L782-783 (inside item 21): the owner "ruled out" a slot-by-slot scan "as a mechanism on 2026-09-13 (the repair walk)". Recorded here as an earlier ruling; the locator is filed against it.
23. L785: "The spiral with the slip (owner's idea; run 2026-09-15)". Followed through, 299 machines. What happened: "No slip sum does better than the plain landing; most do worse ... Verdict: the summed slip does not point to a twin. Closed." (L794-796).
24. L798-800: "Slip as the difference of mirror sizes (owner's definition, 2026-09-15)". "Slip = the difference between the products of two gear sets." Followed through. What happened: "No candidate stands out from the landing's own rate. Closed as run; open to another pairing of the sets if the owner has one." (L808-809).
25. L811-815: "The spiral with the machine slip, as recorded in the handover (2026-09-15)", quoting docs/handover.md 0.3 and 2.1 for cycle slip and machine slip (not marked "owner" in this heading). Followed through, four readings. What happened: "No pointer at the level of a rule ... Closed as run." (L826-828).

### e. CLOSINGS

1. The spiral ruling out residues (L59-62). Class (i): strike rates "3: 0.667 vs 0.667; 5: 0.380 vs 0.400; ..."; "The spiral rules out nothing by residue". Reason attached: "which h sees as a random residue".
2. Other orders (L104-107, table L86-90). Class (i): "order ascending | ... | 117", "striking order ... | 95"; "every other order, the striking order included, lets the sum wander in sign and size".
3. Gear set below sqrt q (L108-110, L91-92). Class (i): "inside the window | 0".
4. Stacking of stages (L97-100, L113-114). Class (i): "a twin at 3 of 299 machines ... no accumulation".
5. Base = all gears below sqrt q (L119). Class (i) with a label: "inside the window 9 of 299"; "the carry-cap wall in spiral form".
6. Alternating-start stacking (L121). Class (i): "inside the window at 36 of 299".
7. Bases beyond {2,3,5,7} on the plain rule (L125): "the next base {2,3,5,7,11} would land near 2310 q and enter the window only from q = 2311."
8. One base flip as the rule (L164-168). Class (i) and (iv): "So one base flip is not the rule ... a twin appears among them at the base-adjusted slot rate (about 0.09 to 0.12 per landing), which gives the geometric pattern seen".
9. Twin rates of the landings read as slot rates (L123, L125, L139, L146-147). Class (iv): "rate 0.099, against 0.102 for a random slot column open to 5"; "the slot rate adjusted for the carried base"; "the gears above the base still meet its endpoint at their own rate."
10. Stacking the spiral with the primorial spiral (L170). Class (i): "a twin at 29"; "Stacking loses the base".
11. The final step's existence question (L197-199). Class (iii): "whether some high gear in reach always passes is the second-sieve statement".
12. The fields link (L227-228). Left open with a name: "which is the open statement."
13. Part (a) of the open item (L251-253). Class (iii): "the same object as the window statement one level down".
14. The band's classes (L299-300). Closed with data and "No closed form: A mod g is the alternating sum of the primes above the base modulo g, which the machine does not fix." Data: "E mod g takes every residue, with no shape" (L291-293).
15. Orders above 3 for a high gear (L374-376). Class (ii): high_gear_no_order_four. "Nothing new appears past order 3." (L365).
16. Approach A (L518-519). Class (i): counts; "The type rules alone do not pick the axis; the E-placed gears still decide."
17. Shape variants (L544-546). Class (i): "Ascending, first flip down, twin pairs as one mirror, and two periods all leave the window at many machines (e.g. sqin desc down: 0 in window; pairs: 0)."
18. Levels without 3 in the deepest base (L582-583). Class (i): "the final step never passes".
19. The descent's remaining statement (L626-629, L718). Class (iii): "What remains is the same statement in its cleanest dress"; "the gap's existence is the open item."
20. Null base and base {2} for the stack (L749-751). Class (i): "null: 11787 holes of 11817 slots; {2}: 35380 of 35408".
21. The twin-gear spans (L761-762). Class (i): "18309 of 314116 slots against 239792 of 4421249 ... the q = 101 reading was noise."
22. The stack locator as a mechanism (L779-783). Class (iii) plus the owner's earlier ruling: "the window statement itself. It is also a scan, slot by slot, which is what the owner ruled out as a mechanism on 2026-09-13".
23. The summed step slip (L794-796). Class (iv): "E itself: twin at 39 of 299 ... No slip sum does better than the plain landing ... Verdict: the summed slip does not point to a twin. Closed."
24. Slip as the difference of mirror sizes (L803-809). Class (iv): counts including "landing - sum 48 of 182 in the window"; "No candidate stands out from the landing's own rate. Closed as run; open to another pairing of the sets if the owner has one."
25. The machine slip (L825-828). Class (iv): "everything else is at or below the landing's own rate. No pointer at the level of a rule; the two 50s are the columns 2S - 1 with S about 43 to 60, low in the window, where twins are dense. Closed as run."
26. Phase 2 as a construction (L195-196). Named: "it is the direct construction again on the gear line".
27. The triple (L437): "Composition of the pair lemma with the two class lemmas; nothing new enters."

### f. LOOSE ENDS

1. "A(q) > (q + 1)/4 ... MEASURED, not proved." (L20-22).
2. The primorial spiral's lower end: "The lower end (E > q) is measured" (L135).
3. "Explorations that start from its endpoint (the closing move, other pairings, other orders, k varying with the gear)" (L44-46). The closing move, pairings and orders are run later; "k varying with the gear" does not appear again in this document.
4. "the two exceptions have passing subsets of other shapes" (L199). Not followed.
5. "a reason the traces of all the fields on the high-gear line never cover it, which is the open statement." (L227-228).
6. The split (L251-256): "(a) the sub-machine's traces on the high-gear line leave survivors ...; (b) among those survivors the high gears' own fields, each striking two classes, do not take every one." Neither part is taken further as a statement.
7. "Standing: the open item is exactly the band and the high gears together: from a column E in the window, some high gear h has E +- 6h open to the band and to the high gears' fields." (L306-309).
8. "Order 2 of g on the h-line is two coupled prime conditions in t: h = a + g t prime (h is a gear) and c = c_0 + 6 t prime." (L334-335). Stated; no follow-up.
9. "The joint pattern of the pair is the alignment of the two anchors: column h against E." (L393-394). No follow-up.
10. "Two leads from B" (L535-537): sqin passing at every machine; sqout landing on a twin at 135 of 295. Later sections add counts (L547, L559-562, L595-597); no mechanism or kernel statement follows.
11. The sub-machine's own primorial spiral landing "ON A TWIN at 112 of 299" (L551). No follow-up beyond the levels run.
12. Levels: "passing final step at ALL 299, 11 included" (L579). No follow-up after L601.
13. C (L598-601): "The level-0 spiral is not needed for the final step to pass". No follow-up.
14. The descent: "the gap's existence is the open item." (L718).
15. Small t (L733-737): "at small t the picture is not stripes at all: it is a list of gears whose tooth happens to sit at that t, i.e. the prime factors of 2 t P_s +- 1 above the base." No follow-up.
16. Slip: "open to another pairing of the sets if the owner has one." (L808-809).
17. Span 0 fails at 27 machines "just below 2 P_s" (L757-758); the locator section changes the base rule (L769-770) and reports no failure, without comparing the two.
18. Two totals for the sub-machine stage, given without comment: "left by every gear of the sub-machine (gears up to sqrt q) 13,334" (L236) and "left by the whole sub-machine 13,382" (L275); likewise twin-column candidates 8,825 (L275) and 8,703 (L519).
19. The position tables are written at q = 499 (and one table at 997) only (L446-447, L465, L483-484).
20. "Not a function of whether q is itself a twin member (research/proof/walk_parts.md)." (L34-35). Pointer only.

### g. CONSTRUCTION ARGUMENTS

1. The step and the closed form (L10-15): "One step moves the column by 4 d_i g_i"; "the spiral ends at E(q) = -1 + 4 A(q)". Complete (kernel).
2. What the endpoint carries (L16-17): "the endpoint is open to every gear dividing A(q) (it sees such a gear as home does)." Stopped at L32: "Everything else at the endpoint is undecided by the walk."
3. The ceiling (L18-19): "A(q) ≤ q, so E(q) < 4q ≤ q² for q ≥ 5." Stopped at L20-22: the lower end is "MEASURED, not proved."
4. Column class (L27-28): "E mod 6 is 1, 3 or 5 in equal shares ..., because the mirrors {2, g} do not carry 3." Stopped there.
5. No residue trace (L60-62): "E = -1 + 4A and gear h strikes it iff h divides 4A - 1 or 4A + 1, and A modulo h is the alternating sum of the other gears, which h sees as a random residue." Stopped at "a random residue".
6. Why descending (L104-105): "Descending is the only order whose alternating sum is pinned (0 <= A <= q, proved)". Stopped there.
7. Why the small gear set fails (L108-110): "its alternating sum is about sqrt(q)/2, so the endpoint sits near 2 sqrt q, below the window at every machine. The higher gears ... are what lift it to 2q".
8. Stacking (L98-100): "the endpoint is the sum of the stage moves, so the stage order does not matter"; "the carried set is the divisors of E + 1, and the stages' sums do not share divisors".
9. Base below sqrt q (L119): "its product must stay below q^2 / 2, and the primorial of sqrt q does not."
10. The primorial spiral's ceiling (L134-135): "A <= q (altSum_le_head) and P <= q/2 give E < q^2." Stopped at L135: "The lower end (E > q) is measured".
11. Base flips (L156-157, L167-168): "all open to the base by construction"; "The base mirror keeps the base carried exactly; it does not steer the other gears." Stopped there.
12. Stacking loses the base (L170): "E + 1 = 4 A1 + 2 P A2 is divisible by the base only when the base divides A1, so the carried set falls back to the plain spiral's and the endpoint leaves the slot grid."
13. The final step (L177-182, L190-193): "It is open to 2 and 3 by construction, and to h itself iff E is open to h (the mirror carries h) ... So each gear forbids exactly two residue classes of h"; "The landing is a twin by the landing law and the square-root rule (every gear up to q consulted, L below q^2). No primality is tested; residues are." Stopped at L197-199: "whether some high gear in reach always passes is the second-sieve statement".
14. The fields link (L221-225): "the two forbidden classes of h modulo g are the trace of the multiples field of g on the landing family {E +- 6h} ... a high gear passes exactly when its landing escapes every field's trace." Stopped at L227-228: "What they do not give is a reason the traces of all the fields on the high-gear line never cover it, which is the open statement."
15. Order ceiling and squares (L216-219): "orders above 7 never appear, as the order ceiling says (5^j <= q^2)"; "The square field never strikes a landing ...: the landings E +- 6h are not squares."
16. After the sub-machine (L241-246): "What takes a sub-machine survivor is always a high gear g above sqrt q dividing L or L + 2, and the struck member is then g times a number free of the gears below sqrt q ... So after the sub-machine the only killers left are the higher:g fields of the high gears themselves". Stopped at L251-256 (the two-part open item).
17. The landing is column h (L263-267): "E = -1 modulo P ... L = E + 6h = 6h - 1 and L + 2 = 6h + 1 modulo every base gear. The landing IS column h ... The base gears' forbidden classes of h are +-6^{-1} modulo g: fixed by the gear, independent of E and of the direction." Stopped at L279-282: "The E-dependence lives only in the sub non-base gears ... Widening the base pushes E out of the window (base product must stay at most q/2), so the E-dependent band is exactly the price of the landing ceiling."
18. The band is forced by the window (L301-305): "a landing E in the window with E = -1 modulo every gear up to sqrt q would need the primorial of sqrt q to divide E + 1, and that primorial exceeds q^2 ... once sqrt q >= 11. So any phase 1 that lands in the window leaves a band of gears between the primorial bound and sqrt q whose classes on the landing are not chosen." Stopped at L306-309: "That is the whole remaining statement, in parts."
19. One field type in three parts (L340-347): class, line, shape; "a prime cofactor at least g has no such divisor (order_two_excludes_smaller): the two never overlap." Complete (kernel).
20. Order 3 is order 2 one level down (L356-358, L364-365): "the type is the last type, one level down"; "Order j in general is the same descent j - 2 times ... Nothing new appears past order 3."
21. A high gear has orders 2 and 3 only (L374-376): "with g^2 > q and the member at most q^2, the cofactor cannot be three primes at least g (high_gear_no_order_four: g^4 <= g c <= q^2 < g^4)." Complete (kernel).
22. The (5, 7) pair (L399-405): "fifteen classes mod 35, the same at every machine with 5 and 7 in the base (E = -1 mod 35)"; "the other seven open classes ... are multiples of 5 or 7 and hold no gear. So for gears the pair leaves eight classes of 35, fixed."
23. The own gear (L426-427): "h strikes its own landing E + 6h iff h | E (left) or h | E + 2 (right) (own_landing_iff), so the step's gear tests only E."
24. A high gear's teeth are positions (L457-459, L477-479): "with h < g the tooth is the single gear h = a or h = b, so a high gear can take only the gears standing exactly on its two teeth"; "it kills only where such a position is a gear still standing."
25. The whole line from E (L500-502): "A gear passes iff it stands on none of the positions. Nothing implicit remains at a given machine." Stopped at "at a given machine".
26. Approach A's exclusions (L511-515): "base gears (E = -1 mod g) bite the landing iff they bite column h itself"; "the axis gear bites iff h | E or h | E + 2". Stopped at L518-519: "The type rules alone do not pick the axis; the E-placed gears still decide."
27. Why sqout lands low (L529-530): "because A' is an alternating sum of gears below sqrt q."
28. Levels need 2 and 3 (L582-583): "Without 3 forced into the deepest base the levels lose the column alignment (E = 1 mod 6) and the final step never passes: the base must carry 2 and 3 at every level."
29. The descent's landing (L611-613, L622-625): "it carries residue -1 at every gear of P_s (open to the base by construction)"; "two classes of t fixed by g and P_s alone, no landing-dependent residue anywhere. The E-dependence of the spiral's classes is gone; the classes are the gear's own against the primorial." Stopped at L626-629: "What remains is the same statement in its cleanest dress: among t from about q/(2 P_s) to q^2/(2 P_s), one t outside the two fixed classes of every gear g above the base with g <= q".
30. Teeth on the t-line (L652-655, L674-681): "each gear's two teeth on the t-line are t and -t: the descent's landing family is symmetric under t -> -t modulo every gear, the mirror property of the primorial P_s seen on the t-line"; "The gap from the L tooth to the R tooth inside a period is P_s^{-1} mod g"; "the twins are the columns no row reaches." Stopped at L680-681: "the window fixing only which columns t are in reach."
31. The first gap (L715-718): "So the descent's landing on a twin at every machine reduces to: the stripes of P_s have a gap at some t at most (q_min^2 - 1)/(2 P_s), which the first ten primorials meet at t <= 12. Exact statement, no landing in it; the gap's existence is the open item."
32. Small t (L723-725, L733-737): "Below the first gap every painting gear has its tooth exactly at t (g > t, so t is on a tooth iff the tooth is t): no periodic small gear reaches these columns, because every gear above the base is larger than the first gap's t (at most 12)." Stopped at L735-737: "the stripes (periodic teeth) only begin to matter once t passes the smallest gear above the base ..., which is beyond the first gap at every primorial to 31#."
33. The stack (L744-747): "the sieve is symmetric about P g, so the mirror image is the sieve itself"; "a hole is a twin as long as every layer is still active; false holes come only from layers that have ended."
34. The locator (L771-773, L779-783): "Every layer is active on span 0, so the first hole is a twin ... nothing new to prove for correctness." Stopped at L780-783: "that it finds anything is the statement that span 0 holds a hole, i.e. a twin in (q, 2 P g_min - 1], which covers most of the window: the window statement itself."
35. The slip sum telescopes (L806-807): "The plain sum of consecutive slips is the first mirror minus the last (186 - 30 = 156 at q = 31), so 'landing - sum' is the landing minus that difference."

LANE 19 COMPLETE
