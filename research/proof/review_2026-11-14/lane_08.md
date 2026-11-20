# Lane 08 reader report

Reader lane 08 of the 2026-11-14 document review. Fresh context. Reports what is written; no evaluation.

## Files and line ranges read

| # | file | range listed | range read |
|---|---|---|---|
| 1 | research/proof/engine_laws_m37.md | 1-651 | 1-651 |
| 2 | research/proof/exhaust_1.md | 1-704 | 1-704 |
| 3 | research/proof/failure_anatomy.md | 1-482 | 1-482 |
| 4 | research/proof/first_realisation.md | 1-700 | 1-700 |
| 5 | research/proof/flank_walk.md | 1-632 | 1-632 |

Every line read: yes. All 3,169 listed lines were read with the Read tool, in the order listed, in consecutive chunks with no gaps. Nothing in the list was left unread. No file outside the list was opened (other than the list file itself, `research/proof/review_2026-11-14/lists/lane_08.txt`).

Conventions used below: `Lnnn` is the 1-indexed source line in the document named in the section heading. Quotes are verbatim from that line. "Within this document" means the reader did not look outside the lane's file list to see whether another document picks an item up.

---

# 1. research/proof/engine_laws_m37.md (lines 1-651, whole file)

Header facts: leads U4 (node 2g.i) and U5 (node R4.b.iv, law register W32) of the whole-tree review; "Prover lane, 2026-09-10" (L3-5). Scripts in `research/anchor235/r72/` prefix `u45_`; outputs untracked; "Nothing committed by the lane" (L7-9).

## a. OBJECTS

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
11. **The tree root's conservative window `(y, y^2]`** (L315-317): "The root question writes the window as `(y, y^2]` rather than as the certified `(y, y'^2)`; the two differ by one rung's section."
12. **`u45_sieve.py`, the reference direct sieve** (L100-104): sieves the full period in column chunks and streams the cyclic gap sequence through four accumulators (gap spectrum, `F_2`, `N(v)`, `J`-run outer maximum for `J = 3..8`).
13. **The descending scan (`u45_outer.py`)** (L115-119): "every word whose adjacent pairs all lie in `D_2(m37)` is enumerated (a complete superset of the realised `J`-windows), sorted by descending outer sum `g_1 + g_J`, and each is decided by the free-phase covering instrument ... The first realised word is therefore the exact maximum."
14. **`u45_member.py`, third decider** (L132-135): "The same covering problem decided by the census DP of 1.4 rather than by search, which also returns the exact NUMBER of columns of the period at which the window occurs."
15. **`D_3(m37)`** (L124-125, L141-157): 30,325 rows, built by `u45_d3.py` running "the r61 operator unchanged from `|D_17(m23)| = 5,345,804`"; "the object `order_law_37_41.md` 2.2 had to do without" (L157).
16. **The exact full-period census as a covering count (`u45_census.py`, "NEW instrument")** (L159-169): "`c(d) = #{ (r_g)_g : no gear strikes offset 0, every offset 1..d-1 is struck by some gear }` which is a dynamic programme over the gears whose state is the set of offsets not yet struck, with equal masks collapsed".
17. **The random-translate control** (L193-196): "the record over random translates of the same gear set and the same length, drawn exactly by taking one uniform residue per gear (CRT), 200,000 translates per rung."
18. **The phase-zero prefix `[0, N)`** (L447-449): "the record over the phase-zero prefix `[0, N)` of the engine's own period -- the same object the wheel table measured".
19. **Gear 5's weight** (L217-218, cited from `neighbour_profile.md`): "`w(s mod 5) = 3, 1, 2, 2, 1` making `v = 7` the first common size at or above 6".
20. **The inherited record** (L478-488, L557-563): "a window's record is the previous window's record unless the new section beats it."

## b. EXACT LAWS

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

## c. UNEXPLAINED REGULARITIES

1. `N(v) <= F_2(M)` for `v >= 6`: 0 exceptions at eight machines; "no proof, no constructive route" (L577); "the covering route is dead (`glue_covering.md` 7) and nothing has replaced it" (L629-630).
2. The `J`-run outer law: "0 exceptions ... anywhere" (L237); no proof given in the document.
3. The `J = 3` cell is nearly tight at every measured machine (`F_2 - outer` = 0, 2, 3 at m29, m31, m37) while deeper cells are slack; listed as "Genuinely open": "why the `J = 3` cell is nearly tight at every machine" (L630-632). (A one-line reason for the slack growing with `J` is given at L512-513; see g.5.)
4. The m37 maximiser `(60, 10, 27)` has span `97 = F_3(m37)`, "so the widest neighbour sum at m37 sits on the widest realised 3-window there is" (L209-210). No mechanism given.
5. Position of the maximising middle: `v = 6, 6, 7, 7, 7, 7, 7` at m11..m31, then `v = 10` at m37 with `v = 7` reaching only 79 (L216-220). The gear-5 mechanism "does not survive the rung" (L219); open item (iii) at L633-635.
6. The window is an outlier among translates only at `y = 23, 29` (99.3rd and 97.9th percentile, L416-417); the section at `p = 23` sits at 0.2% and `p = 47` at 4.0% (L439). The gap at columns 110-135 that causes it is identified (L482-484) but no mechanism is given for why that gap is where it is.
7. At `y = 13, 17` the window's record is below typical (`P(record >= F_W)` = 1.000 and 0.978, L399-400, L417-418). No mechanism given.

## d. OWNER'S WORDS

None attributed to the owner in this document. One quoted sentence whose speaker is the cited document `top_machine_2.md` 3.7, not identified as the owner: "the exactness is the finding, and it is the thing to try to break." (L33-34). Followed through: this branch tests the exactness; result "W32's first-hit exactness on the engine's own window is REFUTED" (L581).

## e. CLOSINGS

1. **D1** "`F_W(y)` is the first hit on the engine's own census." Class (i). Quoted instance: "`y = 23`: `F_W = 25` (columns 110 to 135), prediction 11, in a window of 135 columns." (L594-595)
2. **D2** "Where W32 misses on the window, the miss is the window's own atypicality." Class (i). "at 13 of 13 rungs the median record over random translates already exceeds the prediction, and from `y = 37` up the window sits at the 13th to 36th percentile of that distribution -- an ordinary translate that still misses by +8." (L596-599)
3. **D3** "The `J`-run outer maximum falls with `J`". Class (i). "m31, full period: `J = 7` gives 50, `J = 8` gives 52, witness `(32, 8, 8, 7, 7, 6, 7, 20)`." (L600-602; also L275-279)
4. **D4** "Gear 5's weight `w(s mod 5)` places the profile's maximum at `v = 7`". Class (i). "m37: the maximum over `v >= 6` sits at `v = 10`, and `v = 7` reaches only 79." (L603-605)
5. **D5a** the covering solver of `ol_pattern.py` as the decider for 5-windows at m37. Closed by an instrument-capacity measurement (nearest class (i)): "at span 120-140 with ten gears it exceeds a 4-million-node budget and the meet-in-the-middle fallback does not return; at a 3,000-node budget 57,064 of 65,434 candidates above outer 90 come back undecided." (L606-610)
6. **D5** the covering COUNT (`u45_member.py`) as the fast decider at m37. Closed by an instrument-capacity measurement (nearest class (i)): "it needs 26,903,337 states at span 97, so at m37 it is the cross-check and not the instrument." (L611-613)
7. **Predictions P4, P5, P6, P7 REFUTED** (scorecard L82-85). Class (i), the tables of sections 3.1-3.4.
8. **W32's first-hit model as a law on the engine**: "Node **R4.b.iv**'s open item \"the first-hit model as a law\" is therefore **closed as a law** on the engine and replaced by the regime boundary above" (L584-585). Class (i) (tables L299-313, L451-465).
9. **The small-`N` correction**: "Prior art, in a line and not re-derived: this is the same extreme-value correction that separates Kourbatov's first-occurrence heuristic from the Gumbel law fitted in Kourbatov-Wolf" (L503-505; repeated L565-570 "nothing of it is re-derived here"). Class (iii), outside name.
10. **Stop rules** (L87-91): "The glue lemma, the move and shadow lemmas, the chain and merge laws, the attainment identity and the closure theorem are cited, never re-derived. The first-occurrence heuristic for the primes themselves (Kourbatov ...; Kourbatov-Wolf ...) is W32's own prior art and is not re-derived here". Class (iii), outside name, for the first-occurrence heuristic.
11. **"Neither result is a route to the root."** (L588-590): "The outer law is a cap by `F_2`, and `F_2 - F` is node 5b's quantity; the first-hit statement, even where it holds, prices a typical range and the root question asks about one specific nested range. Both are FACT." No refuting instance and no impossibility proof cited; a reason is stated. Nearest class (iii).
12. **"The root question in disguise."** (L627-628): "A bound on `F_W(y)` itself: the window's record is a twin gap below `y'^2`, so any upper bound on it is a twin-gap bound at the square -- face E." Class (iii).
13. **"Measurement with no structural content."** (L625-626): "The outer law at `J >= 6` at m37; the census beyond `p = 199` for the section scan (the DP's state set, not the mathematics, is the limit)." Closed by that label; nearest class (iii).
14. **The covering route to a proof of `N(v) <= F_2(M)`**: "the covering route is dead (`glue_covering.md` 7) and nothing has replaced it" (L629-630). Closing is cited from another document; its class is not stated here.
15. **"Closed here."** list (L617-619): "U4's out-of-sample question at m37 (both laws, `J = 3..5`); U5's exactness question on the engine's window and on the section records; `D_3(m37)` as an unavailable object; the monotone reading of the outer-law table." Note as written: L617 says `J = 3..5` is closed here, while L620 lists "The `J = 5` cell at m37" under "Left open here" and the scorecard says "`J = 5` NOT CLOSED" (L80).

## f. LOOSE ENDS (within this document)

1. The `J = 5` cell at m37: "`J = 5` still scanning" (L238); "**The `J = 5` cell at m37 is therefore the one part of U4 this lane did not close**" (L270); "An attack is either a better decider at that span (the counting DP of `u45_member.py` needs 27 million states there) or `D_4(m37)`, which would need `K_4(31 -> 37)` and therefore a base dictionary at m23 deeper than 17." (L622-624)
2. The outer law at `J >= 6` at m37 (L625).
3. The census beyond `p = 199` for the section scan (L626; L427-428 "the next cut, `p = 199 -> 211`, needs a record of about 50 columns and the state set leaves the budget").
4. "a proof of `N(v) <= F_2(M)` for `v >= 6`" (L629).
5. "why the `J = 3` cell is nearly tight at every machine ... an attack would ask which 3-runs attain `F_2` and whether the attaining pair can always be separated by a gap of 6 or more." (L630-633)
6. "where the profile's maximising middle sits, now that `v = 7` has failed at m37: the weights of gears 7, 11, 13 enter, and the object is the joint multiplicity of a gap size, not gear 5's alone." (L633-635); the same at L219-220 "the shape argument of 2.5 needs the weights of the other small gears too."
7. Register edit proposed, not shown done: "W32's entry in the law register should carry the rider **\"measured at `N >= 10^4`; low by 1 to 3 units at `N` of a few hundred, and low by up to 14 on the engine's own window, which is nested\"**" (L585-587).
8. "A bound on `F_W(y)` itself" (L627-628), named as face E and not taken further here.

## g. CONSTRUCTION ARGUMENTS

1. **Covering count for `c(d)`** (L161-169): "offset `o` of the window `[0, d-1]` is struck by `g` iff `o = +-u_g - r (mod g)`, so the struck set of a gear depends only on its own residue, and by CRT the residue vector runs over the product of the `Z_g` exactly once per period. Hence `c(d) = #{...}`". Carried through to an instrument. Stops at the state budget: "At m37 the DP leaves the state budget at span 97 (26,903,337 states)" (L138-139); "the next cut, `p = 199 -> 211`, needs a record of about 50 columns and the state set leaves the budget" (L427-428).
2. **Sub-window and mirror pruning** (L120-122): "every 3-subwindow and 4-subwindow of a realised word is realised, and a word and its reversal are realised together (the machine is symmetric under `k -> -k`)". Used to make the descending scan exact. Stops at L264-273: "Below 105 the search solver meets words on which it exceeds its 4-million-node budget ... the covering decision at span 120-140 with ten gears, where the search solver's capacity bound stops pruning".
3. **Openings in the window are twins** (L37-38): "In either range the openings of `{5..y}` are exactly the twin pairs, so the record there is a twin gap in columns." Stops at L627-628: "any upper bound on it is a twin-gap bound at the square -- face E."
4. **Gear-5 weight places the maximising middle** (L216-218, cited): "gear 5's weight `w(s mod 5) = 3, 1, 2, 2, 1` making `v = 7` the first common size at or above 6". Stops at L219-220: "The gear-5 weight argument does not survive the rung: `10` is a `w3` size, the same weight as 5, so the shape argument of 2.5 needs the weights of the other small gears too."
5. **Slack grows with `J`** (L512-513): "the deficit grows with `J` because every extra middle costs at least 6 columns of span that the outer pair cannot have." Stops at that sentence; the monotone form is refuted at m31 (L275-279) and "why the `J = 3` cell is nearly tight" stays open (L630-632).
6. **The nested window inherits its record** (L478-488): "The windows of the engine are **almost nested**: the left edge `6k-1 > y` sits at column 2 at `y = 7` and creeps only to column 10 at `y = 53` ... Each window therefore contains all of the previous one except a handful of columns at the bottom. So the record of a window is the record of the previous window unless the new section beats it." Stops at L487-488 (explains the decay "+14, +13, +10, +8, +8, +5 as the prediction catches up with a frozen record") and L490-493 (the wheels' decades are fresh range; "the engine's rungs add a section of relative size `1 - y^2/y'^2`, which is 5% to 30% of the window, so an outlier survives for six rungs"). No bound follows.
7. **The first-hit formula is biased low at small `N`** (L497-502): "`W/c(d) <= N` sets the expected number of gaps of size `>= d` in the range to one and calls that the record. For a range of a few hundred columns the record's distribution is wide ... and the median of that distribution sits above the point where the expectation is one." Stops at L503-505 with the prior-art line ("not re-derived").

---

# 2. research/proof/exhaust_1.md (lines 1-704, whole file)

Header facts: "The exhaust, first pass (branch R4.b.viii.a)"; parent "node R4.b.viii (the owner's stack of machines)" (L1-3). Scripts in `research/exhaust/r1/`, results untracked (L96).

## a. OBJECTS

1. **The exhaust** (L3-6): "the exhaust is the only object of the three with no measurement and no branch document; every number ever quoted about a tier above the wheels is a top-machine number read at a raised split."
2. **The cuts** (L195-205, L266, L272-274): `cut_0 = q`, `cut_1 = q#`, "`cut_2` is the product of the primes in `(q, q#]`", "`cut_3 = ` the product of the primes in `(30, 215,656,441]`" at `q = 5`; in general `cut_{k+1} = prod { p : cut_{k-1} < p <= cut_k }`.
3. **`CutMono` (O-X1)** (L14-15, L262-264): "carried as a hypothesis in the kernel with the note \"the attack is to find the right elementary form\""; the hypothesis `CutMono q k` that the cut sequence does not fall (`cut_1 <= cut_2?` column, L195).
4. **Tier 3 at base `q`** (L27-28, L122-123): "tier 3 at `q = 5` - gears above 30"; at `q = 7` "the primes in `(210, cut_2]` with `cut_2` about `3.7 x 10^79`".
5. **Tier-3 wheel** (L108-116): "a tier's first gears; the full tier is not enumerable and is not needed, because every wheel law is stated in `(q', m)`". Wheels used: `31, 37, 41, 43` (q = 5), `211, 223, 227` (q = 7), `2311, 2333` (q = 11), control tier 2 `7, 11, 13`.
6. **The loaded exhaust on a range** (L120-122): "tier 3 at base `q` restricted to the gears that act on `[1, N]`, i.e. the primes in `(q#, Q]` with `Q` the largest gear used (`Q = ` the largest prime below `sqrt(N)`)."
7. **The three gear zones of a range** (L39-40, L291-294): "repeating, non-repeating, silent"; repeating `g^2 <= N`, non-repeating `sqrt N < g <= N/2`, silent `g > N/2`; "the zones are defined by the **range** `[1, N]`, not by the tier."
8. **Home strike and echo** (L319-320): "its home strike at `n = g` (present iff `g <= N`); every other strike of `g` is an echo of a strictly smaller gear".
9. **Neither-home-nor-echo strike** (L47-48): "The first strike that is neither needs two gears above `Q` on one number".
10. **The shield** (L136, L155-156): "singleton at `-1` (the shield)"; "one gear's open residues form two arcs, `g - 3` and the singleton `{-1}`".
11. **The step-2 chain on the single cycle** (L163-164): "the **single** cycle `0, 2, 4, ..., W - 1, 1, 3, ..., W - 2` - the period `W` is odd, so doubling is a full cycle."
12. **Admissible number (L57's zone rule)** (L182-183): "for `n <= Q^2`, `n` is admissible iff `n = s P` with `s` `q#`-smooth and `P` either 1 or a prime above `Q`."
13. **Smooth zone and `F_smooth`** (L349-350): "the record of the smooth zone `[1, Q]` (the largest gap of the finite `q#`-smooth pair list, L47's form)".
14. **Quiet zone and `F_quiet`** (L351): "the record of the quiet zone `(Q, Q^2]`"; its dyadic strata, bottom stratum `(Q, 2Q]` (L409, L417-418).
15. **Family `(1, 1)`** (L42-43, L405-406): "that tier's family `(1, 1)`, the twin primes above its top gear"; "does not depend on the split at all".
16. **The smooth-pair list** (L370-384): pairs `n, n+2` both `q#`-smooth below `Q`; the `q = 5` list "saturates".
17. **The window `(Q, Q^2]`, below the cut `[1, Q]` with `Q = q#`, above the window `(Q^2, Q^3]`** (L428, L433, L450).
18. **The exhaust's depth** (L474-476): "the number of its gears that can sit on one number - is at most `floor(log_{p_1} x)`".
19. **The exhaust's share** (L480-481): "The fraction of the machine's open pairs above `Q` that are not twin primes - the fraction the exhaust still has to kill".
20. **The crossover height `Q*(C)`** (L629-632): "`Q*(C)` such that for `Q > Q*(C)` the largest gap of the `C`-smooth pair list below `Q` exceeds the record of `(Q, Q^2]`."

## b. EXACT LAWS

1. **X9 self-similarity, measured** (L493-498; table L134-146): every wheel law L1, L2, L3, L4, L5, L6, L7, L9, L10 (ceilings and counts), L15 "holds verbatim for a tier-3 wheel with its own `(q', m)`". Status: measured, "4 wheels ..., full periods, 18,095,756 residues, 15 law checks each, **0 exceptions**"; "Proof: each law's proof in `top_machine_1.md` mentions only `q'` and `m`."
2. **X10 run-start and chain-start counts** (L500-515): run starts `= prod (g - 2 - L)` for `2 <= L <= q' - 3`; chain starts `= prod (g - 1 - L)` for `1 <= L <= q' - 2`; "the first fails at `L = 1`, where the count is `prod(g - 2)`, not `prod(g - 3)`". Status: proof written in the document (QED, L511); "4 wheels, every `L`, **0 exceptions** to the corrected statement" (L512).
3. **X11 zone laws at a raised split** (L517-521; L173-189): L46, L57, L58, L4 (no gap 4), L10's two ceilings "all hold with `C = q#`". Status: measured, "4 machines, `q = 5, 7`, `N = 10^6, 10^7`; 21,669,556 cells for L57; **0 exceptions.**"
4. **Lemma A (dyadic product bound)** (L234-242): `prod { p prime : a < p <= b } > a^t * 2^{t(t-1)/2}` when `2^t a <= b`. Status: proved in the document from Bertrand's postulate.
5. **Lemma B (the step)** (L244-256): `a >= 5`, `b >= 4a` implies `prod { p : a < p <= b } > b`; with `a >= 16` or `b >= 8a`, `> 4b`. Status: proved in the document.
6. **X12 `CutMono` from `q = 5`** (L258-274, L523-526): "For every prime `q >= 5` and every `k >= 1`, `cut_{k+1} > 4 cut_k`." Status: proof written in the document ("Written for transcription", L232); "Ready for transcription" (L605); kernel already has `cutMono_one` for `cut_0 <= cut_1` (L263). Stated consequence: "the theorems `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent` and `stack_open_iff_twin` become unconditional at `q >= 5`" (L286-287).
7. **X13 exact cause of the degeneracy** (L276-283, L528-532): base case is `prod_{p <= q} p >= 4q`; "fails exactly at `q = 2, 3` (and at the non-prime `q = 4`)". Status: "Verified: `q = 2, 3, 4` fail; `q = 5..13` hold."
8. **Sharp threshold of the elementary lemma** (L220-230): "Over `a = 2..3000`: for `a >= 5` the largest failing `b` never reaches `4a`; the maximum ratio is exactly 2.0000, attained only at `a = 5` (`b = 10`)." Status: measured.
9. **Cut values** (L195-209): `cut_2 = 215,656,441` at `q = 5`; "`cut_3` at `q = 5` has 93,651,247 digits"; `pi(cut_2) = 11,896,487`. Status: computed (segmented sieve; `theta` to double precision, L103).
10. **X14 three gear zones, exact closed counts** (L534-538; table L294-299): incidence count `= sum_{g <= sqrt N} floor(N/g) + sum_{sqrt N < g <= N/2} floor(N/g) + (pi(N) - pi(N/2))`. Status: "4 ranges, identity exact."
11. **X15 redundancy lemma, range form** (L315-332, L540-544): "any integer `g` with `g^2 > N` strikes on `[1, N]` only its own number and echoes of strictly smaller gears; no primality of `g` is used". Status: proved in the document; "7,357,725 strikes at `N = 10^5, 10^6, 10^7`, **0 exceptions**"; "Ready for the Formalist as a range companion to `exhaust_home_or_echo`" (kernel form, L334).
12. **X16 silent gears in pair coordinates** (L546-550): "A gear `g > N/2` touches exactly the two pair positions `g` and `g - 2` of `[1, N]`". Status: proof given; "5,019 silent gears at `N = 10^4, 10^5`, **0 exceptions.**"
13. **Echo share above `sqrt(N)`** (L301-308): 80.84%, 85.16%, 88.05%, 89.99% at `N = 10^4..10^7`. Status: measured.
14. **X17 two home strikes per open pair on the window** (L443-448, L552-556). Status: "Proof: X5 plus the fact that both members are primes above `Q`"; "57,344 incidences at `q = 5, 7`; 2.000 strikes per open pair; **0 neither**."
15. **No exhaust strike on `[1, q#]`** (L428-430). Status: by construction ("nextprime(q#) ... exceeds the whole range").
16. **X18 first non-redundant height and depth** (L472-478, L558-562): first is `p_1^2`; "a number carrying `j` exhaust gears is at least `p_1^j`". Status: evidence "`q = 5`: 961 = `31^2` ...; `q = 7`: 44,521 = `211^2` ...; **0 earlier**."
17. **X19 the exhaust's share above the window** (L480-485, L564-567; table L463-470): 0 on `(Q, Q^2]`, then 36.9%, 62.8%, 75.0%, 82.0%, 86.6% at `q = 5`; 31.0%, 54.0%, 66.1% at `q = 7`. Status: "Exact counts to `10^8` at both bases."
18. **X20 record migrates into the smooth zone** (L386-393, L569-573): "`F_range = max(F_smooth, F_quiet)` exactly at all 9, **0 exceptions**". Status: measured, 9 machines. As written, two pair counts for the `q = 5` list: "by `Q = 10^7` there are only 413 pairs" (L381-382) and "saturates at 423 pairs below `10^13` with largest member 354,365,440" (L572).
19. **X21 the exhaust's own record is ROOT** (L417-424, L575-576). Status: "L59 with 0 exceptions at 4 machines; L63's bound with ratios 7.18, 9.43, 7.67, 13.00."
20. **X22 the U-profile is not universal** (L578-583): holds at `q = 5` tier 3, "**fails** at `q = 7` tier 3 (23 in the bottom stratum against a maximum of 35 in the sixth)". Status: "4 machines, full strata tables."
21. **X23 W1 transfers** (L585-590): gap-3 and gap-5 counts equal at every tier-3 wheel ("12,986 against 12,986 at `q = 5`, 1,292 against 1,292 at `q = 7`, 2 against 2 at `q = 11`"), unequal on control `{7, 11, 13}` ("32 against 34"). Status: measured; "A wheel-level fact with no mechanism".
22. **X24 family `(1, 1)` does not depend on the split** (L592-597): twin count of `(Q, 2Q]` identical at `q = 5` and `q = 7` ("25 at `Q = 997`, 64 at `Q = 3,137`"). Status: measured.

## c. UNEXPLAINED REGULARITIES

1. **W1 / X23**: counts of gap 3 and gap 5 equal when all gears exceed 7, unequal when 7 is a gear; 3 new confirming instances, 1 control failing. "A wheel-level fact with no mechanism, now with three more confirming instances and the same single cause." (L589-590); "W1, the wheels' one unexplained gap-census fact ... three new instances, no new mechanism." (L654-655)
2. **Threshold `b > 2a`**: over `a = 2..3000` the maximum ratio of largest failing `b` to `a` "is exactly 2.0000, attained only at `a = 5`"; "`b > 2a` appears to be the true threshold" (L228-230). Not proved; Lemma B uses `b >= 4a`.
3. **Echo share climbs** 80.8%, 85.2%, 88.1%, 90.0% across four decades (L344-345): "the higher the range, the more of the exhaust's action is duplication." Measured; no mechanism given.
4. **The share curve X19** (L463-470): values 36.9%, 62.8%, 75.0%, 82.0%, 86.6% (q = 5) and 31.0%, 54.0%, 66.1% (q = 7); zero on the window has a mechanism (depth 1), the values above have none stated.

## d. OWNER'S WORDS

1. Parent node: "the owner's stack of machines" (L3).
2. Deliverable (L8-11): "Deliverable, in the owner's words: make the exhaust an investigated object - the tiers measured as objects, `CutMono` given its exact elementary form and a written proof, the zones and the redundancy lemma stated in the stack's coordinate, the exhaust's own record stated, and a census of what the exhaust actually does below and above the window." Followed through: all five items appear in the scorecard (L84-90); verdict "The exhaust is now an investigated object" (L671).
Items 3 to 6 are from the table headed "The owner's predictions (from the brief), recorded so a refutation in the owner's favour is visible" (L53-54; table L56-61).

3. **O1** "all the wheels' laws hold for tier 3 with its own parameters, since they are theorems in intrinsic parameters" (L58). Outcome: "O1 CONFIRMED" (L86); "15 law checks x 4 wheels, 0 exceptions" (L148).
4. **O2** "the record on the range is the smooth-zone record, linear in the largest gear used (L46/L47)" (L59). Outcome: "O2 REFUTED as stated and replaced by a regime law (X20): the record is the smooth-zone record only above a crossover height that the split pushes upward" (L89; L365-367).
5. **O3** "every exhaust strike below the window and inside it is a home strike or an echo, 0 exceptions" (L60). Outcome: "O3 CONFIRMED, 0 exceptions in 57,344 incidences" (L90, L440).
6. **O4** "the exhaust's own record is the conjecture in disguise, exactly as for the wheels" (L61). Outcome: "O4 CONFIRMED" (L89, L423).

## e. CLOSINGS

1. **O-X1 (`CutMono`)**: "This **closes O-X1**" (L285); closed by the written proof X12 (positive closing by proof; none of (i)-(v)).
2. **O-X2 (zones and redundancy lemma)**: "stated in the stack's own coordinate and proved (X14, X15, X16), with an exhaustive check" (L607-609). Positive closing by proof; none of (i)-(v).
3. **O-X4 (the tower's own record)**: "stated (X21) and classified ROOT, with numbers, so it cannot be rediscovered as an open item" (L610-611); pre-registered as "O-X4 is ROOT, not open" (L44); "this is the conjecture, at the exhaust's rung, with the same missing instrument" (L423-424). Class (iii).
4. **O-X3 (no in-use theory)** under "The root question in disguise": "an upper bound on any tier's quiet zone record is a lower bound for the family `(1, 1)`, the twin primes above that tier's top gear" (L619-622); "the ledger already rules it out as a gate item" (L684). Class (iii).
5. **"Measurement with no structural content."** (L615-617): "The digit count of `cut_3` (93,651,247 at `q = 5`) and the `theta`-only estimates above; the strike census tables. They are the object's scale, not its shape." Class (iv) for the census tables / closed by that label.
6. **Node verdict** (L677-681): "Node status: FACT for the structure and the arithmetic; ROOT for the record. Nothing in the exhaust bounds a twin-free run ... The exhaust does not move the wall". Class (iii).
7. **Gate consequence** (L683-686): "Of the exhaust's five open items, three are closed here (O-X1, O-X2, O-X4), one is the root question named (O-X3 ...), and one is a prior-art check (O-X5). On the ledger's own criterion the exhaust no longer has an open structural item." Closed by the ledger's criterion; O-X6 (new, L629) is not in the count of five.
8. **Dead end: "The record as a smooth-zone object at every split."** Class (i): "Refuted at `q = 7` tier 3 by `N = 10^8`: the record is 55 in the quiet zone against a smooth-zone record of 40." (L692-694). (This is the owner's O2.)
9. **Dead end: "The U-profile of the quiet zone as a law."** Class (i): "strata records 23, 20, 21, 27, 30, **35**, 33, 32, 30, 31, 29, 31 - the maximum is in the sixth stratum, not the first." (L695-698)
10. **L10's run-start count at `L = 1`**. Class (i): "At the `q = 5` tier-3 wheel the number of run starts of length 1 is 1,622,985 (the open count `prod(g - 2)`), while `prod(g - 3)` is 1,447,040." (L151-154)
11. **"Enumerating tier 3 at `q = 7`."** (L699-701): "`cut_2` has 80 digits, so tier 3 there has no listing." Closed by a computed size in the repo (nearest class (ii)).
12. **Known results** "cited in one line each and not rewritten" (L16-18, L663-665): Bertrand, Chebyshev's `theta`, Stormer's theorem, the sieve to the square root. In particular the finiteness of the `q = 5` smooth-pair list: "Stormer's theorem, 1897, cited in a line: the list is finite" (L380). Class (iii), outside name.
13. **Instrument error** (L162-166, L702-704): "Counting step-2 chains on a full period by splitting into parity classes is wrong (the period is odd, so doubling is one full cycle); it manufactured `q' - 3` false exceptions at every wheel, including the control." Not a line closing; recorded under "Dead ends".

## f. LOOSE ENDS (within this document)

1. **O-X6, the crossover height** (L629-636): "find `Q*(C)` such that for `Q > Q*(C)` the largest gap of the `C`-smooth pair list below `Q` exceeds the record of `(Q, Q^2]` ... an upper bound for `Q*` needs only an **upper** bound on a prime gap, which is available in the literature, unlike the twin case. *This is the one item in the exhaust where the missing instrument is a known theorem rather than the conjecture.*" Also L680-681: "it hands back one item (O-X6)".
2. **O-X5 (prior art)** "stands. Nothing here was found in the literature under the stack framing, but no systematic search was run ... X10 and X13 are the two items most likely to be genuinely new and the two cheapest to check." (L625-628)
3. **X12 transcription**: "Ready for transcription; mathlib's `Nat.exists_prime_lt_and_le_two_mul` is the only import needed beyond arithmetic." (L605-606); "The kernel hypothesis can be discharged." (L646-647). Not shown done here.
4. **X15 formalisation**: "it is ready for the Formalist" (L339); "Ready for the Formalist as a range companion to `exhaust_home_or_echo`" (L544). Not shown done here.
5. **X10 as a register correction**: "a correction to the wheels' own law register" (L650-651). The register edit is not shown here.
6. **`b > 2a`** "appears to be the true threshold" (L230). Not proved.
7. **The `q = 7` tier-3 crossover**: "it has not done so by `N = 10^8`, where the two are 40 against 55 - the crossover is just above." (L366-367). Not measured.
8. **W1 / X23**: "no new mechanism" (L655).
9. **The depth ladder**: "every layer above is a depth-`j` statement at height `p_1^j`" (L477-478); "The exhaust cap X5 is the depth-1 case of a ladder of statements." (L562). No depth-2 statement is written.
10. **O-X3 (no in-use theory)** "stands" (L620).
11. Share curve at `q = 7` beyond `10^3 Q^2`: cells "-" (L469-470).

## g. CONSTRUCTION ARGUMENTS

1. **Self-similarity (T1 / X9)** (L26-30): "X1 says every top-machine law is stated in `(smallest gear, gear count, range)` only, so tier 3 is the top machine at a raised split ... with zero exceptions, because the proofs never mention where the tier sits." Measured to hold (L148-149). Stops at the record: L677-680 "Nothing in the exhaust bounds a twin-free run".
2. **The cut sequence must climb (T2 / X12)** (L32-35): "The cut sequence climbs because a cut is a product of **many** primes above the previous cut, and Bertrand puts a prime in every dyadic interval." Carried to a complete written proof (L258-274). Did not stop.
3. **The degeneracy at `q = 2, 3` (X13)** (L280-283): "with `cut_1 < 4 cut_0` there is at most one dyadic interval inside `(cut_0, cut_1]`, so Bertrand guarantees only one prime, and a single prime `p <= b` never exceeds `b`. That is literally the observed `q = 3` failure: `(3, 6]` contains only 5, and `cut_2 = 5 < 6 = cut_1`." Did not stop.
4. **A gear above `sqrt(N)` cannot strike non-redundantly twice (T3 / X15)** (L37-40, L328-332): "On `[1, N]` a gear above `sqrt(N)` cannot strike twice with a cofactor above 1, so its only non-echo action is its own number"; proof "`g m <= N < g^2` gives `m < g`; the least prime factor `r` of `m` satisfies `r <= m < g`". Did not stop.
5. **Silent gears (X16)** (L331, L546-548): "`g | n` in `[1, N]` forces `n = g`, and `g | n + 2` forces `n + 2 = g`." Did not stop.
6. **The shield makes the one exception in the run count (X10)** (L155-160, L507-511): "one gear's open residues form two arcs, `g - 3` and the singleton `{-1}`; a window of length `L >= 2` fits only in the long arc, so each gear contributes `g - 2 - L`, but a window of length 1 fits in the singleton too ... In the step-2 order the two teeth `0` and `g - 2` are adjacent ..., so the open residues form a **single** arc of length `g - 2` and there is no exception". Did not stop.
7. **The step-2 chain is one cycle** (L163-164): "the period `W` is odd, so doubling is a full cycle." Did not stop (instrument correction).
8. **No exhaust strike below the cut** (L428-430): "The exhaust's smallest gear is `nextprime(q#)`, which exceeds the whole range, so **the exhaust makes no strike at all on `[1, q#]`**". Did not stop.
9. **Open pairs of the window receive exactly two home strikes (X17)** (L443-446): "In `(Q, Q^2]` a pair left open by the primes `<= Q` has both members prime and above `Q`, so the only exhaust gears dividing either member are the members themselves." Did not stop; it gives no bound on the record (X21).
10. **First non-redundant height and depth (T5 / X18)** (L46-49, L472-478): "The first strike that is neither needs two gears above `Q` on one number, so it is at `nextprime(Q)^2` and not before"; "a number carrying `j` gears above `Q` needs `n >= p_1^j`". Stops at L477-478: "The exhaust cap X5 is the depth-1 statement; every layer above is a depth-`j` statement at height `p_1^j`."
11. **The exhaust's own record (T4 / X21)** (L417-424): "By L59 the bottom stratum `(Q, 2Q]` of a tier's quiet zone contains only primes and numbers smooth to the tier's lower cut, so its open pairs are the tier's family `(1, 1)` - **twin primes above `Q`** - together with pairs having a smooth member. The tier's own record on its quiet zone is therefore bounded below by the prime gaps of `(Q, 2Q]` that contain no smooth number ..., and an **upper** bound on it is a lower bound on the density of twin primes in a short interval above `Q`." Stops at L423-424: "this is the conjecture, at the exhaust's rung, with the same missing instrument."
12. **The split sets where the record lives (X20)** (L368-369, L389-391): "\"smooth\" means `q#`-smooth, so raising the split makes the smooth condition much weaker and the smooth-pair list much denser, and its gaps much smaller"; "The smooth-zone record is eventually `Q - 2 - s`, linear in `Q` with slope 1 ... so the smooth zone wins at every base, but only above a crossover height". Stops at L629-634: "the exact crossover is not in closed form ... an exact `Q*` is again a prime-gap statement".
13. **The U-profile belongs to the split (X22)** (L581-583): "the bottom stratum is family-starved only while the smooth list is thin; at the raised split it carries 1,052 open pairs with a smooth member against 123, so it is no longer the sparse stratum." Stops at that sentence.
14. **The family `(1, 1)` cannot be touched by the split (X24)** (L405-406, L595-597): "the family `(1, 1)` of a tier is the twin primes above its top gear and does not depend on the split at all"; "raising the split adds families and changes none, and the family that carries the record's obstruction is the one that never changes." Stops at that sentence.

---

# 3. research/proof/failure_anatomy.md (lines 1-482, whole file)

Header facts: "The anatomy of the failures, and what any proof must do (2026-09-18, round 73)" (L1); later sections are dated by round, 74 to 101 (L99-L472). "Every route tried between rounds 40 and 72 has now stopped, and each stop is a kernel statement rather than an impression." (L3-4)

## a. OBJECTS

1. **Mirror, carrying** (L9-13): "A mirror switches off exactly the gears dividing its product"; "the mirror carries at most log2(q^2) gears".
2. **Landing** (L13, L72-73): "A landing inside the window obeys 2 M k <= q^2"; "The pair at the landing N is the factorisation N^2 - 1 = (N - 1)(N + 1)".
3. **Walk over several mirrors** (L17-19): "lands on the multiples of their greatest common divisor, and is open exactly to the gears of that gcd".
4. **Flip** (L19-21): "a flip preserves the phase of a gear only if the gear divides the axis modulus".
5. **Candidates / candidate line** (L23-24): "Candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q)/(2M)".
6. **Free regime / the step lemma's hypothesis** (L28-29): "The step lemma needs every live gear above twice their number".
7. **Live gear and silent gear** (L41-43): "A gear is either a factor of the landing, in which case it is silent forever, or it is live, in which case it strikes two classes of every candidate line."
8. **Two teeth** (L33-34): "each gear has exactly two teeth on any candidate line - one per member of the pair".
9. **The window statement** (L73-74): "for every q some N in (q, q^2] has N^2 - 1 a product of exactly two primes."
10. **Structured landings and control** (L47-49): "Landings of the form 2^a 3^b - maximal algebraic structure, two gears carried - against the next twin centre above each, whatever its shape".
11. **The chain** (L86-88): "a landing serves every machine from its square root up to itself, so the whole range below 2.76 x 10^32 is settled by six twin pairs".
12. **The Lucas certificate machinery** (L89-90): "certify a prime in the logarithm rather than the square root of its size".
13. **Run bound / paired Jacobsthal function j2** (L121-125): "a bound on the paired Jacobsthal function j2 names an open column in every run of that length"; "a run bound J with 6(q + J) + 1 < q^2 gives the window statement."
14. **A named residue class** (L143-144): "carrying names the mirror's multiples, the period rule names a class modulo the product of the gears it dodges, a walk names the gcd's multiples."
15. **The alignment** (L158-160): "at 0 every gear sits at residue 0 and the neighbours are unreachable - a gear striking them would divide 1. The same alignment recurs at every multiple of a primorial, which is what the mirror buys."
16. **Free configuration and the adversaries** (L248-250, L264, L275): "could the teeth be CHOSEN to cover a window?"; "a greedy adversary"; "simulated annealing over the free configuration"; "the free configuration - two classes per gear, chosen at will".
17. **Rigid (real) configuration** (L256-257): "In the real configuration every gear reads the same consecutive line, so its two classes are tied to every other gear's".
18. **The machine's worst stretches** (L279-281): "the longest struck runs of the gears to P with their real teeth".
19. **The cut and the ratio to independence** (L287-291): "Split the gears at a cut. A failure needs the gears above the cut to strike every survivor of the gears below it"; "the actual ratio to independence".
20. **Block** (L301): "A block is the union over g of the kills of higher:g covering every column".
21. **The fields** (L302-308): "multiples is a rigid lattice at share 2/g with a bounded stray. squares is one column per gear, always the upper member ... lower:g reaches the survivors of the smaller gears only at the powers of g ... products:j is a relabelling of the higher fields. higher:g takes its lattice share of the survivors of the gears below g".
22. **The five interactions** (L349-355): member coprimality; stacking bounded by size; joint strikes are one class modulo the product; truncation; the cofactor recursion.
23. **The adversarial residue vector / shift vector** (L364-366): "one free entry per gear - the shift of the window's start against the gear's first tooth - and the tooth pair is rigid: three times its separation is -1 modulo the gear".
24. **Stretch** (L376, L389): "For consecutive gears p < q", the range `(p^2, q^2]`.
25. **Square-residue vector, killer configuration, the realisable vector** (L389-393): "At a stretch (p^2, q^2] the adversary's shift at gear h is a square residue, fixed by p mod h"; "each stretch has one realisable vector, p's own, since p is the only prime with that gear set".
26. **Prime-compatible killers** (L402-403): killers with no zero residue ("A prime's residues are never zero below itself").
27. **The six rules** (L418-419): "rigid pair, coprimality, size, one-class joint strikes, the stretch rule, the location law."
28. **Dead stretch, dead run, infinite dead run** (L428-435): "A dead stretch is finite by definition, about p x gap / 3 columns"; "An infinite dead run is not a run of any gear set but an unending sequence of stretch-to-stretch handovers".
29. **Plug** (L452-454): "in the stretch above p_2^2 the newly established gear plugs the base's holes only at p_2 times a prime at least p_3".
30. **The four requirements** (L60-75): not silence its way out; not count strikes; name a candidate, not a population; face the pair as one object.

## b. EXACT LAWS

Kernel-named (status as the document gives it: kernel statement, with file where stated):

1. `landing_gear_never_strikes`, `mirror_gear_never_strikes` (L10): a mirror switches off exactly the gears dividing its product.
2. `silence_costs_primorial`, `primorial_le_of_silence` (round 73, L12): no live gear at or below X needs the product divisible by X#.
3. `carried_le_log` (round 64, L13): the mirror carries at most log2(q^2) gears.
4. `gcdL_dvd_combo`, `landing_open_of_dvd_combo` (round 55, L19): a walk lands on multiples of the gcd and is open exactly to its gears.
5. `mirror_times_candidates` (round 56, L24): candidates number at most (q^2 - q)/(2M).
6. `keeping_move_free` (round 57, L29); `small_gear_uncarried` (L30); `free_regime_unreachable` (round 71, L31); `keeping_move_free_sharp` (L32-33): "gears 5, 7, 11 and the start 370 leave every candidate of a seven-long run struck".
7. `chain_covers`, `chain_covers_upto`, `mult_chain_window`, `window_statement_below` (L86-88): the range below 2.76 x 10^32 settled by six twin pairs.
8. `oneflip_teeth` (L91): the teeth law.
9. `perfect_power_landing` [proofs/LandingForms.lean] (L103-104): "the only landing that is a perfect power is 4."
10. `openness_periodic` (round 74, L111-112): "openness to a gear set depends only on the column modulo the product of that set".
11. `window_of_column_gap`, `window_statement_of_gap_law` [proofs/JacobsthalWindow.lean] (L124).
12. `class_has_closed_column` [proofs/ClassIndistinguishable.lean] (L145-146): "every class, of every modulus, contains columns whose lower member is composite - as far out as one likes."
13. `open_columns_for_any_gears`, `no_column_open_to_all_gears` [proofs/AlignmentLimit.lean] (L163-168).
14. `aligned_neighbour_factor` (L187-188): "if no gear up to B divides n and n > 1 then n has a prime factor above B."
15. `gears_above_every_bound` [proofs/AlignmentLimit.lean] (L203-204).
16. `zero_not_invertible` [proofs/AlignmentLimit.lean] (L219-220).
17. `window_has_prime` [proofs/AlignmentLimit.lean] (L229-230): "every window holds a prime, by Bertrand".
18. `top_gear_cofactor` [proofs/FailureConditions.lean] (L293-295): "a gear in (q/2, q] strikes a survivor only through a member that is the gear itself or the gear times one prime in (q/2, 2q)"; extended at L307-308 "for g above q^(2/3) its members are g^2 and g times a prime".
19. `square_is_upper_member` [proofs/FieldBlocking.lean] (L303-304); `lower_on_survivor_is_power` (L305).
20. `square_lone_killer_iff` (L321-322): squares "combines on the square's column exactly when g^2 - 2 is composite".
21. `no_gear_both_members`, `no_three_large_on_member`, `joint_strike_class` (L350-352).
22. `teeth_separation` (L365-366): "three times its separation is -1 modulo the gear".
23. `new_gear_only_square` [proofs/StretchRule.lean] (L376-377): "a member in (p^2, q^2] divisible by q is the square q^2 or already divisible by a gear at most p".
24. `strike_after_square_isSquare` [proofs/KillPositions.lean] (L414-415): "A gear strikes p^2 + a only if -a is a square modulo it".
25. `open_at_multiple_of_product` (L429-430): "every multiple of the product is an open column".
26. `rough_member_form` [proofs/StretchRule.lean] (L440-441).
27. `plug_law` [proofs/StretchRule.lean] (L451-454).
28. `kill_needs_run` [proofs/StretchRule.lean] (L474-475): "a dead stretch is a struck run from the square at least as long as the stretch."

Measured (range and exception count as written):

29. Landing structure (L51-52): "smallest multiplier reaching the next landing: structured 38.4, control 15.2 / gears carried: structured 2.00, control 4.00". Range not stated in this document.
30. Exponent table (L129-133): "needed exponent 2 in q"; "proved by the ladder exponent 4.266 (fundamental lemma, docs/novel j2-upper-bound)"; "sifting floor exponent 4"; "truth, measured (ln q)^2 (longest run 34 to 251 for q = 101 to 2003, against windows of 1,684 to 668,335 columns)".
31. Greedy adversary (L250-252): "leaves 5 to 9 percent of the window uncovered at every size tested, while the configuration the residues actually take leaves about twice that."
32. Annealing adversary (L264-266): "still never reaches zero at any size tested (8 of 135 at q = 29, 86 of 1683 at q = 101), although the sum of 2/h exceeds 1 throughout."
33. Closest real calls to 10^7 (L267-269): "the largest distance from a machine to its first twin is 1722, at q = 9923987, which is 6.6 (ln q)^2 and 1.75 x 10^-11 of the window; the largest share of a window ever needed is 0.0545, at q = 11."
34. Exhaustive free configuration (L275-278): "NO configuration covers the window for any machine up to 19"; later "exact and negative to q = 23" (L358-359). The sentence at L276 is run together as written: "(and no free configuration covers   5   634,932,505 (708 s) at 23, still running in the background; the search grows about a hundredfold per gear, so this one is near a day in Python and is left to finish on its own at 29)".
35. Machines just below primorial multiples (L278-279): "ordinary (worst 1.85 (ln q)^2 against the record 6.6)".
36. Worst stretches (L279-282): "4, 6, 10, 17, 24, 33 columns for P = 7 to 23, and a machine placed at each reaches its first twin within 2.42 (ln q)^2."
37. Ratio to independence at q = 5003 (L291-292): "0.81 at the cut q/2 (needed 6.4), 1.11 at q^0.75 (needed 2.3), 1.03 at q^0.5 (needed 1.35)".
38. higher:g share (L306-307): "measured at 1.000 to three decimals below sqrt q and a band mean of 1.00 above".
39. Pairs (L315-317): "pairs with at least one gear below sqrt q overlap on the survivors exactly as independence says, ratio 1.000 to four decimals over tens of thousands of coincidences; pairs of two large gears overlap 11 percent less, flat from q = 1009 to 2003."
40. Triples (L327-331): 20,000 stratified triples per machine; "all three gears below sqrt q both ratios are 1.000; with one large gear 0.998 and 0.997; with two large gears 1.03 ...; with three large gears 0.72 to 0.85 against independence but 0.90 to 0.97 against the pairs, on counts of 42 and 31."
41. Quadruples (L337-341): 4000 per stratum; "zero, one or two large gears both ratios are 1.00 within 0.05"; "three large gears 0.88 and 0.82 against independence"; "four large gears one coincidence at q = 1009 and none at 2003".
42. Shift-vector search (L368-370): "no residue vector kills any window for machines 11 to 37, and the fewest uncovered columns any vector reaches grows with the machine - 6, 3, 7, 6, 8, 14, 14, 21."
43. Stretches (L383-384): "Across all 666 consecutive-gear stretches below q = 5000, none is twin-free; the fewest twins in a stretch is 2." (L395-396): "Over all 2260 stretches to 20000 none is twin-free; fewest twins 2 at the narrowest, 147 at the fewest above p = 10000."
44. Killer configurations (L390-395): "EXIST in the residue space from p = 17 on, at every stretch tested from p = 37"; "376 of 85,085 at 17-19; 1.7 million of 1.08 billion at 29-31; none at 19-23, 23-29, 31-37"; "p's own vector is never among them."
45. Prime-compatible killers (L402-406): "at 17..19 every killer needs a zero"; "at 29..31 48,896 prime-compatible killers exist and 29's own vector is two residues away from one"; fraction "falls like exp(-c p / ln^2 p) with c near 2.3 (2.7 x 10^-3 at p = 29, 5 x 10^-6 at p = 107, none in 200,000 samples from 137 on)".
46. Location law read on real machines (L416-418): "about half the gears are eligible at each position and every actual killer lies in its class."
47. Paired Jacobsthal lengths (L430-431): "33 columns for the gears to 23".
48. Short kill by a small lift (L455-456): "the square of the prime 26987 starts a run of 40 columns fully struck by the gears up to 59 alone (its own stretch is 53,980 columns)."
49. Plug position identity (L462): "p_2 p_3 - p_1^2 = p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2)". Measured (L464-466): "over 2260 triples below 20000: the consecutive product sits on a base-open column 12.4 percent of the time, a non-consecutive product 15.5 to 16.6 percent, free residues would give 19.7."
50. Runs above a square (L475-478): "Measured to 200,000: the record run above a square is 703 columns at p = 171233 against a stretch of 1,027,452; the largest share of a stretch ever covered from its square is 0.32 at p = 19 and never a tenth above p = 1000; the records sit at 2 to 5 times (ln p)^2 while the stretch grows like p."

## c. UNEXPLAINED REGULARITIES

1. No free configuration covers the window for any machine up to 19 (exhaustive, L275-278), to 23 (L358-359); annealing never reaches zero (L264-266). "Counting permits a cover; no configuration found delivers one." (L266-267). No mechanism given.
2. No shift (residue) vector kills any window for machines 11 to 37, and the fewest uncovered columns grows "6, 3, 7, 6, 8, 14, 14, 21" (L368-371). No mechanism given.
3. No stretch twin-free: 666 stretches below q = 5000 (L383-384), 2260 stretches to 20000 (L395), fewest twins 2. No mechanism given.
4. "p's own vector is never among them" (the killers) (L394-395); "What keeps the machine alive is that its configuration at each stretch is p's own residue vector, and no rule ties that vector away from the killers." (L420-422)
5. Killers exist at 17-19 and 29-31 and "at every stretch tested from p = 37", but "none at 19-23, 23-29, 31-37" (L390-394). No mechanism given for which stretches have killers.
6. Records on the (ln q)^2 scale: longest run "34 to 251 for q = 101 to 2003" (L132-133); first-twin distance "6.6 (ln q)^2" (L268); runs above a square "2 to 5 times (ln p)^2" (L477-478); worst stretches "within 2.42 (ln q)^2" (L281-282). Measured; no mechanism.
7. The real configuration leaves "about twice" what the greedy adversary leaves (L250-252); "the rigid configuration kills about half as well" (L258). A description (rigidity against independence) is given, no derivation of the factor.
8. Pairs of two large gears overlap "11 percent less, flat from q = 1009 to 2003" (L317). A cause is named (the cofactor constraint, L318-319); the value 11 percent is not derived.
9. Triples with two large gears "1.03, a slight excess of overlap" (L329); quadruples with three large gears show "less avoidance than the three large pairs alone would give (about 0.70)" (L339-340). No mechanism given.
10. Prime-compatible killer fraction "falls like exp(-c p / ln^2 p) with c near 2.3" (L405-406): "a Cramer-style heuristic, recorded as one, not a proof" (L407).
11. Consecutive product on a base-open column 12.4 percent, non-consecutive 15.5 to 16.6, free residues 19.7 (L464-466). Causes named: "size" and "the Lemke Oliver and Soundararajan bias" (L466-468), an outside object.
12. "the runs a square can start grow polylogarithmically" (L457). Measured statement, no mechanism.

## d. OWNER'S WORDS

The document does not name the owner. It records questions as "Asked ..." and answers ideas put to it without naming the asker; they are listed here as written.

1. L162: "Pushed to the limit the picture suggests a twin at \"infinity plus or minus one\"." Followed through in section 8: "Two of the three steps hold, both proved in proofs/AlignmentLimit.lean" (L162-163); result "The alignment therefore exists at every finite level and nowhere in the limit; the quantifiers do not commute." (L170-171)
2. L178: "Asked whether treating infinity as a number would make the alignment argument work." Followed through in section 9 (extended reals, profinite integers, nonstandard integers); result "the same statement, not an easier one" (L184); "The finite shadow is proved: `aligned_neighbour_factor`" (L187); "The problem is the window, not the alignment." (L189-190)
3. Section 10 title "A top number and its mirror side (round 78)" (L193) and L195: "Zero and the negatives are a good precedent for extending the number concept, but they are the precedent for an extension that KEEPS the arithmetic." Result: "Every extension that adds a top element loses something the machine needs" (L196-197); `gears_above_every_bound`; "an argument of this shape decides the answer by choosing its axioms - in either direction." (L205-206)
4. Section 11 title "Adopting infinity, as zero was adopted (round 79)" (L209): "The analogy is fair and the systems exist." (L211). Result: `zero_not_invertible`; "adopting zero cost one operation at one point; adopting a top element costs either the far side, or primality, or nothing but the transfer that leaves the question unchanged." (L221-222)
5. L241: "Asked the inverse question: what could stop the machine producing twins as q grows?" Followed through over rounds 81 to 101 (sections 13-31): adversaries, exact covers, the property a failure would need, fields singly and in pairs/triples/quadruples, residue vectors, stretches, killers, location law, the plan. Final result: "the plan is closed: no machine rule forces a kill, none forbids one, and the machine's survival is a fact about where the primes sit in their own residue spaces and the run-length exponent." (L480-482)
6. L254-255, a correction of framing recorded in the text without attribution: "The comparison is between two configurations of the same object, not between structure and arithmetic: the machine's structure is the arithmetic of the actual residues viewed a different way."

## e. CLOSINGS

1. **Stop 1, silencing** (L9-15). Class (ii): `silence_costs_primorial`, `primorial_le_of_silence`, `carried_le_log`. "Linear gain, geometric price."
2. **Stop 2, composing mirrors** (L17-21). Class (ii): `gcdL_dvd_combo`, `landing_open_of_dvd_combo`. "There is no way to add carried sets, only to intersect them."
3. **Stop 3, gears against candidates** (L23-26). Class (ii): `mirror_times_candidates`.
4. **Stop 4, pigeonhole** (L28-33). Class (ii) with a kernel witness: `free_regime_unreachable`, `keeping_move_free_sharp` ("gears 5, 7, 11 and the start 370 leave every candidate of a seven-long run struck"). The same paragraph adds a label, class (iii): "Two teeth per gear is the dimension-2 sieve, which is also where the analytic route stops: parity blocks 2 and no distribution hypothesis lifts it (round 72, and the j2 ceiling already on record in docs/novel)." (L35-37)
5. **Structure of landings beyond factorisation** (L45-56). Class (i): "smallest multiplier reaching the next landing: structured 38.4, control 15.2 / gears carried: structured 2.00, control 4.00"; "Shape does not help; divisibility does."
6. **Counting strikes** (requirement 2, L65-67): "Counting can only win through cancellation between gears, which is the sieve, which is where parity stops." Class (iv) with the label of (iii).
7. **The open statement** (L96): "The open statement is unchanged and remains the twin prime conjecture in the machine's words." Class (iii).
8. **Naming a candidate open** (L108-113). Class (ii): `silence_costs_primorial`, `openness_periodic`. "Both levers stop at about 2 log2 q gears."
9. **The run-bound route (j2)** (L127-135): "So the route is open in form and closed in strength, and the closure is parity again." Class (iii) ("sifting floor exponent 4 (Selberg's 2 kappa; below it is parity)", L131).
10. **Naming a class** (section 7, L143-153). Class (ii): `class_has_closed_column`; then a label, class (iii): "That is the parity obstruction in the machine's own terms" (L152).
11. **A twin at "infinity plus or minus one"** (section 8). Class (ii): `no_column_open_to_all_gears`; "the quantifiers do not commute" (L170-171).
12. **Infinity as a number** (section 9, L178-185). Class (iii): extended reals, profinite integers ("it is the sieve's local picture"), nonstandard integers and the transfer principle ("the same statement, not an easier one").
13. **A top number** (section 10, L195-206). Class (iii) for the named systems (projective line, ordinals, surreals, nonstandard integers); class (ii) for `gears_above_every_bound`.
14. **Adopting infinity as zero was adopted** (section 11, L211-222). Class (ii): `zero_not_invertible`; class (iii) for the named systems (projective line, surreals, hyperintegers, wheel algebras).
15. **One member against two** (L232-236): "the same 1-against-2 stops Chen at almost primes and the Maynard-Tao line at 6." Class (iii).
16. **A total kill** (L243-246): "A total kill is impossible by density ... Any counterexample is therefore local: the uncovered columns pushed outside one window, which is the run-length question of section 6." An argument stated in the text (no kernel name cited); the remainder is closed by reference to section 6, class (iii).
17. **A freer arrangement** (L258-259): "Whether a freer arrangement could ever close a window is the same exponent-2 knife edge as before." Class (iii).
18. **The property a failure would need** (L295-296): "The property is absent in every state measured, reversed where the requirement is largest, and not constructible by a free adversary at any size reached." Closed on measurements at q = 5003 (L291-292) and `top_gear_cofactor`; class (i) for the measured ratios / (ii) for the top cut.
19. **Single fields** (L308-310): "No field has a member that can enter a blocking state; a block would need the fields' shares to stop overlapping, which is not a property of any one field." Closed on kernel lemmas and a measured share ("1.000 to three decimals"); nearest class (iv). Within it, "products:j is a relabelling of the higher fields" (L305-306) is closed by that label.
20. **Pairs of fields** (L322): "No pair of fields can combine into a blocking state." Closed on a measured ratio and "an overlap term of about 4/(g1 g2) of the survivors, negligible against them" (L320). Class (iv).
21. **Triples of fields** (L331-332): "Everything a triple does is explained by its pairs, and the pure three-body term shrinks toward 1 with q. No triple of fields can combine into a blocking state." Class (iv).
22. **Quadruples of fields** (L341): "No quadruple of fields can combine into a blocking state." Class (iv).
23. **Many-body interactions** (L355-359): "None can coordinate gears across a window." Includes a label: "joint strikes are one class modulo the product (`joint_strike_class`, the Chinese remainder theorem, so lattices carry no interaction)" (L351-353), class (iii); remainder "open beyond as exponent 2" (L359).
24. **Protection in the constraint's shape** (L390-392). Class (i): "killer configurations EXIST in the residue space from p = 17 on ... so the protection is not in the constraint's shape" ("376 of 85,085 at 17-19; 1.7 million of 1.08 billion at 29-31").
25. **The killer-fraction decay** (L405-409): "a Cramer-style heuristic, recorded as one, not a proof." Class (iii).
26. **Do the six rules forbid a dead stretch** (L419-423). Class (i): "They do not forbid a dead stretch: the killer configurations of round 94 obey all six and cover." Then: "An impossibility proof would be a seventh rule - a relation among one prime's residues against its own gears - and the machine's interactions carry none." (asserted; no instance or kernel name cited at this line).
27. **Length as protection** (L431-433). Class (i): "From P = 17 those runs are long enough to cover a twin-gear stretch, so length does not protect the stretch - position does".
28. **An infinite dead run** (L433-435): "the rules bound each link and do not forbid the sequence." Left without a rule either way.
29. **Later gears** (L441-446): "No rule on record forces or forbids that covering." Left without a rule either way.
30. **Concept 2** (L452-454). Class (ii): `plug_law`, "concept 2 reduces to concept 3."
31. **Concepts 2 and 3** (L466-469): "the correlation of consecutive primes' residues, the Lemke Oliver and Soundararajan bias, explained by the Hardy-Littlewood conjectures. Concepts 2 and 3 rest on that outside object; no machine rule forces or forbids the covering a kill would need." Class (iii).
32. **Concept 1** (L478-479): "Concept 1 closes as position permits, length forbids, and the length is the conjecture." Class (iii), with measured data to 200,000.
33. **Concept 4** (L479-480): "concept 4 the accounting of the rest". Class (iv).
34. **The plan** (L480-482): "the plan is closed: no machine rule forces a kill, none forbids one, and the machine's survival is a fact about where the primes sit in their own residue spaces and the run-length exponent."

## f. LOOSE ENDS (within this document)

1. Requirement 3, "Name a candidate, not a population" (L68-71): "Requirement 3 is the one no route has met" (L77); "every gear from there up to sqrt(N) - all but logarithmically many of them - has no naming mechanism in this machine, and a proof needs one." (L115-116)
2. Requirement 4, "Face the pair as one object" (L72-75): "Every mechanism the machine has treats the two members separately, as two teeth; the statement is about them jointly." No later section builds the joint object; section 12 restates the 1-against-2 difference (L232-236).
3. The exhaustive free-configuration search at 29: "left to finish on its own at 29" (L276). No result at 29 is recorded in this document; the result at 23 is ("exact and negative to q = 23, open beyond as exponent 2", L358-359).
4. "Whether a freer arrangement could ever close a window is the same exponent-2 knife edge as before." (L259)
5. "the question is whether a small integer can carry an adversarial residue vector" (L357-358).
6. "The question is whether a prime is ever congruent, modulo every gear up to itself at once, to a killer vector of its own stretch." (L396-397). Section 25 takes it up and ends: "A proof would need a property separating the class of a prime of the gear set's own size from the killer classes, and the machine supplies only that the class's lift is small." (L407-409)
7. "at 29..31 48,896 prime-compatible killers exist and 29's own vector is two residues away from one" (L403-404). Not followed further.
8. Killers "none at 19-23, 23-29, 31-37" (L394). Not followed further.
9. "An impossibility proof would be a seventh rule - a relation among one prime's residues against its own gears" (L422-423). None supplied.
10. "An infinite dead run is ... an unending sequence of stretch-to-stretch handovers, each a finite event; the rules bound each link and do not forbid the sequence." (L433-435)
11. The multiplicative interleave: "the product of two later primes' residues against the base must hit the residue of each open column's member, in every period, using primes that exist at the right sizes. No rule on record forces or forbids that covering." (L443-446)
12. The plug's column condition: "a quadratic in the base's residue with no factorisation" (L463-464). Not followed further.
13. The fewest-uncovered sequence "6, 3, 7, 6, 8, 14, 14, 21" (L370). Not followed further.
14. The run-bound gap: needed exponent 2, proved 4.266, measured (ln q)^2 (L129-133).

## g. CONSTRUCTION ARGUMENTS

1. **Silencing** (L9-15): "A mirror switches off exactly the gears dividing its product ..., so to leave no live gear at or below X the product must be divisible by every prime up to X, hence by X# ... A landing inside the window obeys 2 M k <= q^2, so the mirror carries at most log2(q^2) gears". Stops at L14-15: "carrying is divisibility, and divisibility is multiplicative ... Linear gain, geometric price."
2. **Composition** (L17-21): "a flip preserves the phase of a gear only if the gear divides the axis modulus, so two flips preserve only what both preserve." Stops at L21: "There is no way to add carried sets, only to intersect them."
3. **The trade** (L23-26): "the mirror's product is both the price of carrying and the spacing of the candidates. One object does both jobs, so the two can never be bought together." Stops at L26.
4. **Two teeth and pigeonhole** (L28-35): "each gear has exactly two teeth on any candidate line - one per member of the pair - so n gears cover at most 2n positions while they stay large, and more as soon as one is small." Stops at L30-31: "A mirror that fits the window always leaves a small gear live (`small_gear_uncarried`), so the hypothesis fails for every mirror".
5. **The single lever** (L41-43): "the machine's only lever on a gear is divisibility. A gear is either a factor of the landing, in which case it is silent forever, or it is live, in which case it strikes two classes of every candidate line. Nothing in between, and nothing else." Stops at L55-56: "So the lever is exactly one, and `silence_costs_primorial` prices it."
6. **Requirement 1** (L62-64): "Silencing the gears below X costs X#, and the window affords q^2. So at most about 2 log2 q gears can ever be switched off, out of pi(q)." Stops at L64.
7. **Requirement 2** (L65-67): "The live gears have divergent reciprocal sum, so the strikes on any candidate line outnumber the candidates by a factor that grows like log log." Stops at L67: "which is the sieve, which is where parity stops."
8. **Requirement 3** (L68-71): "Such a reason cannot come from the gear set - it has to come from the candidate's own arithmetic." Stops at L77.
9. **Requirement 4** (L72-75): "Every mechanism the machine has treats the two members separately, as two teeth; the statement is about them jointly." Stops at L75.
10. **The chain** (L86-88): "a landing serves every machine from its square root up to itself, so the whole range below 2.76 x 10^32 is settled by six twin pairs". Stops at that bound.
11. **Naming closed is free** (L104-106): "x - 1 divides x^k - 1, so the lower member is composite unless x = 2; then k must be prime, and for odd k the upper member is divisible by 3. Identities of this kind are plentiful and all negative." Stops at L106.
12. **Naming open by congruence** (L110-113): "openness to a gear set depends only on the column modulo the product of that set ..., so a congruence choice over the gears up to X names a class of period X# and needs X# <= q^2 - q to meet the window." Stops at L113: "Both levers stop at about 2 log2 q gears."
13. **Run bound gives the window** (L122-125): "a run bound J with 6(q + J) + 1 < q^2 gives the window statement." Stops at L135: "the route is open in form and closed in strength, and the closure is parity again."
14. **The machine can only name a class** (L143-153): "Every mechanism names a residue class ... every class, of every modulus, contains columns whose lower member is composite ... The witness is explicit: solve 6m = 1 mod p together with m = r mod M, which is possible for any gear p outside 6M, then push past any bound with multiples of M p." Stops at L150-152: "So \"the columns of this class are twin columns\" is never a true statement, and the machine can only ever name a class. Whatever separates the twin columns from their neighbours inside a class is invisible to residues."
15. **Alignment at the origin** (L158-173): "at 0 every gear sits at residue 0 and the neighbours are unreachable - a gear striking them would divide 1. The same alignment recurs at every multiple of a primorial"; "no column is open to every gear, since the member above 1 has a prime factor." Stops at L170-172: "The alignment therefore exists at every finite level and nowhere in the limit; the quantifiers do not commute. The window statement asks for the pattern in between - a column whose gear set is fixed by the column's own size - and that is exactly what neither fact supplies."
16. **Alignment pushes the factor up** (L187-190): "Alignment never removes the factor; it pushes it above the aligned set. Only the square-root rule turns that into primality, and only below B squared." Stops at L189-190: "The problem is the window, not the alignment."
17. **No top number in a ring** (L203-206, L218-220): "above every bound there is another gear. A framework with a largest number is not the framework that has the primes"; "in any ring with 1 different from 0, no element satisfies 0 * x = 1." Stops at L221-222.
18. **One class against two** (L232-236): "A gear strikes one class of a single number and two classes of a pair. From that follows the free-regime cut at n against 2n, a reciprocal-sum deficit of log against log squared, and sifting dimension 1 against 2 - and parity bites only at dimension 2." Stops at L235-236.
19. **A total kill is impossible** (L243-246): "each gear takes two classes, so the columns no gear touches have density the product of (1 - 2/h), which is positive, and the uncovered set is a union of classes modulo the primorial. Any counterexample is therefore local". Stops at L246: "which is the run-length question of section 6."
20. **Rigid against free** (L255-258): "In the real configuration every gear reads the same consecutive line, so its two classes are tied to every other gear's; in the adversarial one each gear's classes are chosen independently." Stops at L258-259.
21. **What a failure needs at a cut** (L287-295): "A failure needs the gears above the cut to strike every survivor of the gears below it ... So a failure needs the large gears' teeth to fall on the small gears' survivors far more often than their share, by a factor that grows without bound as the cut rises"; "The top cut runs the other way for a proved reason: a gear in (q/2, q] strikes a survivor only through a member that is the gear itself or the gear times one prime in (q/2, 2q)". Stops at L295-296.
22. **Field by field** (L301-310): "A block is the union over g of the kills of higher:g covering every column, so the question of a blocking member is a question about higher:g, and the other fields feed it." Stops at L308-310: "a block would need the fields' shares to stop overlapping, which is not a property of any one field."
23. **Pair avoidance** (L318-320): "a column both large gears strike has members g1 p and g2 p' with p, p' prime, a solution of g2 p' - g1 p = 2 - and it acts on an overlap term of about 4/(g1 g2) of the survivors, negligible against them." Stops at L320.
24. **The five interactions** (L349-359): "None can coordinate gears across a window. A block needs a relation among the residues of one integer, q, modulo different gears, and there is none beyond size". Stops at L357-359: "the question is whether a small integer can carry an adversarial residue vector, which is the free-configuration question, exact and negative to q = 23, open beyond as exponent 2."
25. **The rigid tooth pair** (L364-368): "the tooth pair is rigid: three times its separation is -1 modulo the gear ... To kill, the shifts' rigid pairs must cover the whole window, equivalently the truncation strays of every tuple must sum to exactly minus the positive main term of Legendre's identity." Stops at the exact search, L368-371.
26. **What a gear to come can do** (L376-382): "a member in (p^2, q^2] divisible by q is the square q^2 or already divisible by a gear at most p ... So the arriving gear closes only its own square's column, every other column the gears up to p left open in that stretch is a twin of the machine q, and a slot near N is decided by the gears up to sqrt N with nothing later touching it. A kill therefore requires a specific configuration of present gears - their rigid tooth pairs covering a stretch of about p x gap / 3 columns just above p^2 except at the next square - and a permanent kill requires it at every consecutive pair beyond some point." Stops at the measurement, L383-384.
27. **One realisable vector per stretch** (L389-393): "the adversary's shift at gear h is a square residue, fixed by p mod h ... each stretch has one realisable vector, p's own, since p is the only prime with that gear set". Stops at L396-397 with the question of whether a prime is ever congruent to a killer vector.
28. **A prime's residues are never zero** (L402-403): "A prime's residues are never zero below itself, and at 17..19 every killer needs a zero, so no prime could have killed that stretch". Stops at L403-404: "at 29..31 48,896 prime-compatible killers exist".
29. **The location law** (L414-416): "A gear strikes p^2 + a only if -a is a square modulo it ...: the square's neighbour p^2 - 2 admits only gears 1 or 7 mod 8, the next lower member p^2 + 4 only gears 1 mod 4, and so on, one class condition per position." Stops at L419-420: "They do not forbid a dead stretch: the killer configurations of round 94 obey all six and cover."
30. **A dead run is finite; position protects** (L428-433): "every multiple of the product is an open column ..., so no run spans a period"; "the run would have to begin at p^2, a point square modulo every gear." Stops at L434-435: "the rules bound each link and do not forbid the sequence."
31. **Later gears never kill singly** (L440-445): "Above p^2 and below p^3 a member no gear up to p strikes is a prime, a prime square, or a product of two primes above p ... So later gears never kill singly: a dead run across adjacent stretches is the base pattern's struck run with its holes plugged by squares and two-prime products of later primes, and the interleave is multiplicative". Stops at L445-446: "No rule on record forces or forbids that covering."
32. **The plug law** (L452-457): "the newly established gear plugs the base's holes only at p_2 times a prime at least p_3, so across stretches the plugs are exactly the squares and products of near-consecutive primes". Stops at L456-457: "Position permits a kill; the length needed grows like p x gap / 3 and the runs a square can start grow polylogarithmically."
33. **The plug's position** (L462-464): "The plug's position is fixed by the gaps - p_2 p_3 - p_1^2 = p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2) - and its column is base-open when the partner p_2 p_3 -+ 2 is rough, a quadratic in the base's residue with no factorisation." Stops at L468-469: "Concepts 2 and 3 rest on that outside object".
34. **A kill needs a run** (L474-475): "a dead stretch is a struck run from the square at least as long as the stretch." Stops at L478-479: "position permits, length forbids, and the length is the conjecture."

---

# 4. research/proof/first_realisation.md (lines 1-700, whole file)

Header facts: "Theorist lane (Fable), 2026-09-11. Parent: `research/proof/proof_skeleton.md` section 13" (L3); scripts in `research/anchor235/r74/` prefix `xm_`; outputs untracked; "Nothing is committed." (L7-8). "Vocabulary used here, by construction (section 0.1): column, run, section, stretch. Not used: window (except when quoting a document that uses it), rung, ladder, descent." (L10-11)

## a. OBJECTS

1. **Column** (L19): "Column `k` is the pair of numbers `(6k - 1, 6k + 1)`. Column 0 is `(-1, 1)`."
2. **Gear and teeth** (L20-22): "Gear `g` (a prime `>= 5`) strikes column `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`; equivalently iff `g` divides a member of the column. The gear's two **teeth** are the residue classes `u_g` and `-u_g`; their distance is `d_g = 2 u_g mod g`."
3. **Engine `{5..p}` and its period** (L23-25): "`P_p = prod_{5 <= g <= p} g`; the struck/open pattern repeats with period `P_p` and is symmetric under `k -> -k` (the mirror)".
4. **Open column** (L26-27): "no gear strikes it; column 0 is open under every engine".
5. **Run** (L28-30): "A **run** of length `l` at column `x` is: columns `x, x+1, ..., x+l-1` all struck ... The project's record `F(p)` is the largest DISTANCE between consecutive openings, so the longest run has length `F(p) - 1`."
6. **`x_min(p, l)`** (L31-32): "the least `x >= 1` such that the engine `{5..p}` has a run of length `l` at `x`."
7. **The cut, `a`, `b`, the section, `l_p`** (L35-40): "`a := (p^2 - 1)/6` is the column whose upper member is `p^2` (struck by `p`); `b := (p'^2 - 1)/6` ... The **section** at the cut `p` is the columns whose members lie strictly between `p^2` and `p'^2`: columns `a+1 .. b-1`, of which there are `l_p - 1` with `l_p := (p'^2 - p^2)/6 = b - a`."
8. **Step 8 in position form** (L41-47): "Step 8 at the cut `p` says the section holds an open column ... Since `a` is struck, that is: **no run of length `l_p` starts at column `a`.**"
9. **The covering instrument** (L48-55): "A pattern (a set OPEN of offsets that must be open, its complement CLOSED in `[0, S]` that must be struck) is realised iff some phase vector strikes no offset of OPEN and every offset of CLOSED ... it decides existence over the whole period."
10. **A cover of a run, `M_C`** (L56-63): "an assignment of each offset `o` in `[0, l-1]` to a gear `g(o)` and a tooth `s(o) in {+1, -1}` ... the columns realising a given cover form ONE residue class mod `M_C = prod_{g used} g`".
11. **Sole strike, forced gear, `U(p, l)`, `M_U`, `r_U`** (L67-70): "an offset struck by exactly one gear is a **sole strike**; the gear is **forced** at that run ... `U(p, l)` := the set of forced gears of the run at `x_min(p, l)`, `M_U := prod U`, `r_U := x_min mod M_U`."
12. **Twin-gear coincidence columns** (L73-76, cited): "for twin gears `(g, g+2)` the columns struck by both are the four classes mod `g(g+2)`: `(g+1)/6` ..., `(g^2 + g - 1)/6`, `(g(g+2) + 1)/6` (the twin-product column) and `(5 g(g+2) - 1)/6`."
13. **`S_p(l)`** (L117-119): "`S_p(l) = sum_{d >= l+1} (d - l) c_p(d)` is the number of columns per period at which a run of length `>= l` starts (`c_p(d)` the gap census)"; `rho = S_p(l) / X` on the scanned range (L381).
14. **`L_a(p)`** (L208-209): "the length of the run at the square column `a` measured from `a` (the columns `a, a+1, ...` up to the first open column)"; "`L_a(p) = L_1(p)`, the first-twin offset above `p^2` in columns" (L216-217).
15. **`x^{>=a}(p, l_p)`** (L294): "the first run of length `l_p` starting at or after `a`."
16. **The staircase** (L237, L253-254): "the running-record staircase `(x_i, r_i)` (which is `x_min(p, .)`)"; "One row per record-breaking run".
17. **The CRT-minimum instrument (`xm_words.py`)** (L238, L607-610): "exact-cover search over (gear, residue) ..., every leaf walked upward to the least column that also satisfies the free gears"; "It extends `ol_pattern.py` from existence to position."
18. **Kill map** (L239, L480): "gear per column, `+` = struck by both".
19. **The tooth family and its killers** (L168-169, L417-418): "Every gear `g` of `{5..p}` with teeth `+-v_g`, `1 <= v_g <= (g-1)/2` (the real engine is `v_g = min(u_g, g - u_g)`); does the member strike every column of the section `a+1 .. b-1`?"
20. **The initial run of home strikes** (L274-276): "the columns `1..` holding `5, 7, 11, 13, ...` themselves, E7's initial run".

## b. EXACT LAWS

Status line of the document: "PROVED (in writing): C1-C5. Kernel: none." (L644)

1. **C1** (L186-195): "the set of realising columns is a union of `|V|` classes, and the first realisation is the least positive element of that union ... `x_min(p, l) = min_C (least element of C's class)`". Proved in writing; the two instruments "agree at every gate".
2. **C2** (L197-199): "`M subset M'` implies every run of `M` is a run of `M'`, so `x_min(M', l) <= x_min(M, l)` for every `l`." Proved in writing.
3. **C3** (L201-206): "For `x + l - 1 < b` ... a run of length `l` at `x` under `{5..p}` is `l` consecutive columns with no twin prime pair". Proved in writing. Measured: "`x_min = 1, 53, 59, 111` for `l` up to `4, 5, 11, 24` at every engine from m19 to m53."
4. **C4** (L208-218): "step 8 at p <=> L_a(p) < l_p <=> the first run of length l_p at or after a does not start at a"; "`L_a(p) = L_1(p)`". Proved in writing.
5. **C5** (L226-231): "the run's column is at least the least element of its forced class `r_U mod M_U`". Proved in writing. Measured: "`x_min(p, l)` IS the least element of its forced class at 82 of 82 rows with at least two forced gears".
6. **`x_min(p, l) <= P_p / 2`** for every realised `l` (L32-34), by the mirror.
7. **`L_1 < (2p+1)/3 <= l_p - 1/3`** (cited, L218-220): "measured at every prime cut to `10^7` with 0 exceptions ... (`frontier_floor_1e7.md` section 5, the r3 first-twin scan, node R4.d.i.a's arc bound)". Status here: "ROOT: `L_a(p) < l_p`; equivalently the arc bound `L_1 < (2p+1)/3` with `l_p >= (2p+2)/3`." (L647); "measured to `10^7`, no mechanism" (L579).
8. **Gates** (L237-238): `F = 7, 11, 18, 25, 34, 43, 58, 88` at m11..m37 (8 of 8); `x_min(23, 33) = 12,694,429`; `x_min(23, 24) = 111`; `x_min(47, 27) = 398`; widest gaps 63, 65, 65, 72 at m41..m53 (4 of 4); openings before the first record runs 3 of 3 against the scan; m37 `90,816,580,902` against the scan's `90,816,580,903`.
9. **The staircases `x_min(p, l)`** (table L257-270): complete at m11..m37, prefixes at m41..m53. Status: exact scan.
10. **Shared prefix rows** (L274-278): `x_min = 1` up to the initial run of home strikes ("length `2, 2, 4, 4, 4, 6, 6, 6, 9` at m11..m41"), then `53`, `59`, `111` "at every engine from m19 on: these are the twin gaps `(311,313)..(347,349)`, `(347,349)..(419,421)`, `(659,661)..(809,811)`, by C3."
11. **Nested rows** (L279-284): `5,643`, `6,024/6,026`, `35,561/35,564`, `102,273`, `254,736`, `27,819,088`, `16,365,163,681` recur across engines; "`x_min(31, 30) = 6,026 < x_min(29, 30) = 102,273`".
12. **Section rows** (table L296-309): "the first twin above `p^2` sits at column `a + L_a` at all 12 cuts, 12 of 12" (L293); "`L_a / l_p` ... is at most 0.375 (`p = 11`) on these twelve cuts" (L325); frontier scan maximum to `10^7` "`0.7714 x (2p+1)/(3 l_p) <= 0.7714` at `p = 53`" (L327-328).
13. **P4 at `p = 29`** (L311-318): "the engine `{5..29}` has its first run of length 20 at column 111 ..., below the square column 140; and its first run of length 20 AT OR AFTER the square column starts at 148, eight columns into the twenty-column section, and runs to 169 past the section's end at 160."
14. **Record first realisations** (table L332-345): m11 151, m13 123, m17 118, m19 111, m23 12,694,429, m29 200,906,186, m31 1,468,940,243, m37 90,816,580,903, m41 630,700,131,373 ("two methods agree"); m43 "`<= 233,885,349,904,191` (a verified realisation ... stopped ... before certifying it as the first)"; m47, m53 not decided.
15. **Words of m37 w.r.t. 41** (table L354-361): first realisations; `(27, 41)` and `(41, 27)` mirror, "`x + x' = P - 68`"; `(21, 14, 41, 22)` "not realised".
16. **X1 first-hit floor `x_min . rho >= 1/4`: REFUTED** (L381-397): min 0.0014 (m19, `l = 24`, `x = 111`); "80 of 647 cells below 1/4 over m11..m53; medians 0.48-2.40" (L586).
17. **X2 quadratic floor `x_min >= (3/8) l^2`: REFUTED** (L406-413): at `l = 24` ("`111 / 216 = 0.514`") for `p = 19..31` and at `l = 4..9` for every engine. Twin-cut identity: "`(3/8) l_p^2 = (p + 1)^2 / 6 >= b - 1/3`" (L411).
18. **The tooth family at the section** (table L420-434): killers 0 at cuts 7, 11, 13, 19, 23, 31 (exhaustive); 15 of 1,440 at 17 (1.042 %); 6,030 of 1,995,840 at 29 (0.302 %); `>= 1` by search, verified, at 37, 41, 43, 47, 53. "Second measurement: a plain per-member loop (no bitmasks) gives 15 and 6,030 at 17 and 29" (L436).
19. **Every gear used** (L458-459): "At every row with run length `>= 11` every gear of the engine is used (m23..m41, 78 rows, 0 exceptions), the columns are struck `1.29` to `1.74` times on average".
20. **Every gear forced at the record** (L472-473, L589): "7 of 7 engines have every gear forced at the record (m11 and m13 too: 3 of 3, 4 of 4)"; "9 of 9 engines".
21. **`k* = 0`** (L473-477): "at 82 of 82 rows with at least two forced gears `x_min` is the least element of its forced class"; "`M_U / x_min >= 4.5 x 10^2` at m31's `r = 32`, the tightest".
22. **Twin-gear coincidences** (table L503-512): 44 observed against 51.6 by chance over 70 rows.
23. **Sparse large gears in the section** (L97-100): gears `g > l_p` make "at most `2` strikes" in the section "(at most one column per class)". Status: from the construction.

## c. UNEXPLAINED REGULARITIES

1. `L_1(p) < l_p` at every cut "measured to `10^7`, no mechanism" (L579); the stronger `L_1 < (2p+1)/3` with 0 exceptions (L218-220).
2. Every gear of the engine is forced at the record, 9 of 9 engines m11..m41 (L472-473, L589). No mechanism given.
3. Every gear is used at every row with run length `>= 11`, 78 rows, 0 exceptions (L458-459). No mechanism given.
4. `L_a / l_p <= 0.375` on the twelve cuts with the real teeth (L325, L569-571), while two-tooth family members with other teeth kill the section at 17, 29, 37..53.
5. Which cuts have family killers: none at `p = 7, 11, 13, 19, 23, 31` (exhaustive), some at `17, 29` and every cut from 37 to 53 (L444-452). The document says "what decides is the gears' capacity against the section" and "The pattern is not \"short sections only\"" (L447-449); no rule for which cuts is given.
6. The fraction of the period at which the record first appears: 0.39, 0.025, 0.0014, 0.00007, 0.34, 0.19, 0.044, 0.073, 0.012 (L672-673); "is the first realisation of the record at a fraction of the period that falls with `p`" is posed (L678-680).
7. Coincidence columns appear "at the chance rate or below it (44 against 51.6)" (L514); at m31 6 against 10.74 (L509). No mechanism for "below".
8. "The steps are erratic" (L285-288): thirteen levels in one step then `472 x` later at m37; seventeen levels then `38.5 x` at m41. Recorded as "a sequence of outliers".
9. Runs of the record length per period: 2, 2, 20, 20, 4, 2, 4 at m11..m31 (L334-340). No mechanism in this document.

## d. OWNER'S WORDS

None attributed to the owner. The document answers "the brief" (author not named) and its parent document; those items, as written:

1. The brief's target (L46-47, L149): "the brief's form `x_min(p, l_p) > p'^2 / 6 = b + 1/6`". Outcome: "**the quantifier is wrong**: step 8 is `L_a(p) < l_p`, the run at the square column (C4) ...; `x_min` is below the square column at `p = 29`" (L592).
2. "the note in the brief" (L90-96): for `x >= a` every gear has already struck many columns below `x`, so "inside the section no gear is in the state \"not yet engaged\"". Outcome: recorded as given by the construction; "E6/E7-type arguments ... say nothing about the section" (L95-96).
3. "the brief's Q3: twin-gear coincidences" (L163); "are the first long runs built on twin-gear coincidences?" (L495). Outcome: "**No.** The coincidence columns appear in the first runs at the chance rate or below it (44 against 51.6)." (L514)
4. The parent's framing (L4-5): step 8 "is a statement about WHERE the engine's long runs sit, not how long they are". Outcome: "The first realisation `x_min(p, l)` is an exact object ... and it is not the object step 8 is about." (L632-633)

## e. CLOSINGS

Dead ends table (L654-662), "each with its refuting instance":

1. "step 8 as `x_min(p, l_p) > p'^2/6` (first run of the section's length anywhere)". Class (i): "`x_min(29, 20) = 111 < a = 140`, the twin gap 659..811" (L656).
2. "a first-hit floor `x_min >= P/(kappa S(l))`". Class (i): "m19, `l = 24` ... `x_min . rho = 0.0014` (`700 x` early)" (L657).
3. "a floor uniform in `l`, `x_min >= c l^2`". Class (i): "`111 < 216`" (L658).
4. "a floor from the forced class `x >= r_U` (C5)". Class (i): "`r_U = x` at 82 of 82 ... the inequality is an identity" (L659).
5. "the first long runs as twin-gear coincidence structures (arc floor)". Class (i), the instance being a count comparison: "44 observed against 51.6 by chance" (L660); "The arc-floor object ... is a fact about the prefix and plays no part in where the long runs sit." (L518-519)
6. "step 8 from the two-class covering structure with the real gears". Class (i): "teeth `(1,1,2,6,1)`: section 49..59 struck" (L661).
7. "a lower bound from a smaller engine". Class (ii) (C2, proved in writing) with an instance: "`x_min(31, 30) = 6,026 < x_min(29, 30) = 102,273`" (L662).

Other closings:

8. **The position form of step 8** (L218-222): "**Stop line:** that object is measured at every prime cut to `10^7` with 0 exceptions ...; the position form of step 8 is R4.d.i.a's measured object in other words, and it is not re-derived here." And L578-579: "The step is therefore ROOT in position form as it is in count form: `L_1(p) < l_p` at every cut, measured to `10^7`, no mechanism." Class (iii).
9. **The "first realisation" formulation** (L599-601): "This closes the \"first realisation\" formulation: the first run of the section's length ANYWHERE is the wrong object". Class (i) (p = 29).
10. **Stop rules** (L108-112): "Capacity bounds on the cover ... bound LENGTH and are the Jacobsthal-type argument: noted, not re-derived. The least element of a single CRT class is the classical CRT minimum: not re-derived. The first-hit count model (W32 ...) is a count and is used only as a comparison column." Class (iii) for the first two; class (iv) for the third.
11. **A lower bound on a position from the construction** (L546-549): "There is no such bound: `r_C` is `s u_g - o (mod g)` per used gear, any residue can occur, and the least element of a class is its residue." Closed by argument in the text plus C5's measured emptiness; then "the larger engines converge to the primes, whose first run of length `l_p` at or after `a` is the twin gap at `p^2`, i.e. the root" (L550-551), class (iii).
12. **A lower bound by counts** (L575-578): "a lower bound on `x_min` by counts would be a lower bound on the minimum of spread positions, which does not exist." Class (iv), with the instance "fail by `700 x` at the prefix's outliers".
13. **Positional structure in the kill maps** (L489-493): "Nothing in these maps is positional ... that order has no structure the maps show (r34's q2b looked at the record vectors of m7..m23 for agreements with the gears' first strikes and multiples of `5g`, and found chance rates; the same holds here)." Closed on "chance rates"; no number is given here for "the same holds here".
14. **E6/E7-type arguments for the section** (L95-96): "say nothing about the section". Closed by the construction argument of L90-100.
15. **"Measurement with no structural content."** (L672-673): "The fractions of the period at which records first appear ...; the coincidence counts." Class (iv).
16. **"Root question in disguise."** (L674-675): "`L_a(p) < l_p`; `x^{>=a}(p, l_p) > a`; any floor on `x_min` at `l = l_p` valid for the primes." Class (iii).
17. **Open item (i)** (L676-678): "[answered in the same round: the cover search over the teeth kills the sections at 37 and 41; the family's behaviour at the cuts 43..59 is one millisecond search each and is measurement only]". Class (i) for 37 and 41; remainder closed as "measurement only".
18. **P6's threshold** (L515-517): "The pre-registered threshold \"fraction below 0.5\" was the wrong statistic ...; P6's reading stands and its number is replaced by the chance comparison."
19. **Prior art** (L624-628): "the first-twin offset `L_1` and its arc bound are `frontier_floor_1e7.md` / R4.d.i.a, rediscovered here in position language and stopped; the first-hit model is W32 (Kourbatov-type), used only as a comparison". Class (iii) (in-repo node name and an outside name).
20. **Verdict** (L640-642): "Where the difficulty moved: nowhere new; it is confirmed to sit in `u_g = 6^{-1} mod g` at the square column, the same brick as V12, V17 and the fusion remainder".

## f. LOOSE ENDS (within this document)

1. Record positions at m43, m47, m53: "Not finished, measurement only ... the CRT instrument needs more than its time limits there; a resumable search with a memo, as r73's `fl_next.py` has, would finish m43 in a few hours." (L669-671); m47 "running when this was written" (L344).
2. "The order of the CRT images: is the first realisation of the record at a fraction of the period that falls with `p` (0.34, 0.19, 0.044, 0.073, 0.012 at m23..m41)? A count of record runs per period by the census instrument (`u45_census.py`) at m37 and m41 would say whether the first is early relative to its copies or whether the copies are many; measurement only." (L678-682)
3. "The nested staircase: at which levels does the added gear PRECEDE (create an earlier first realisation) rather than lengthen in place, as a function of the gear's residue at the old run; r69's full-period exceptions are the same object." (L682-685)
4. "the argument must use `u_g = 6^{-1} mod g`, i.e. that gear `g`'s two classes are exactly the multiples of `g` among `6k -+ 1`." (L559-560). No argument using it is given.
5. The six cuts with no family killer (7, 11, 13, 19, 23, 31): P7's refutation clause called 0 killers "a mechanism to hunt" (L172-173); the document records "at those six cuts step 8 is a fact of every two-tooth engine with those gears (the cover problem over the teeth is unsatisfiable)" (L567-568) and stops there.
6. "That last fact is the one structural constraint the section's position imposes: the gears above `l_p` are sparse in it, at most 2 strikes each." (L99-100). Not used later in the document.
7. `p = 29`: "the at-or-after quantifier is tight to 8 columns" (L317-318); the run at 148 inside the section. Not followed further.
8. P4's size prediction at 47 and 53 "is not decided: the scans stop at `4 x 10^11`" (L321-322).
9. The family at the cuts beyond 53: "the cuts 43..59 is one millisecond search each" (L677-678); the table ends at 53 -> 59 (L434).
10. Hand-off: "What survived and where it goes: the CRT-minimum instrument ..., the nested staircases, the family's section killers as the obstruction's smallest instance. Node R4.c.iii.a / R4.d.i.a: the position form is theirs." (L648-650)

## g. CONSTRUCTION ARGUMENTS

1. **Column 0** (L26-27): "column 0 is open under every engine (`0 = +-u_g` is impossible)."
2. **The mirror halves the search** (L32-34): "the mirror sends a run at `[x, x+l-1]` to one at `[P_p - x - l + 1, P_p - x]`, and one of the two starts at or below `P_p / 2`".
3. **A cover fixes one residue class** (L58-66, C1 L186-195): "Given the cover, every gear that is used has its residue fixed ... and every gear that is not used is free. So the columns realising a given cover form ONE residue class mod `M_C`". Stops at L101-104: "Does not give: any lower bound on the least element of a residue class from the class alone. A class mod `M_C` has its least element anywhere in `[0, M_C)`, and which residue the cover fixes is the arithmetic of `+-u_g - o`, which nothing in the covering condition constrains toward large values."
4. **Monotone in the gear set** (L84-89, C2): "Adding gears moves every first realisation EARLIER or leaves it. Hence a LOWER bound on `x_min({5..p}, l)` cannot come from a smaller engine; it must come from the engine itself or from a larger one." Stops at L87-89: "The largest engine is all the primes, whose first run of length `l` below `p'^2 / 6` is the first twin gap of `l` columns: the root object."
5. **Every gear is engaged at the section** (L90-100): "For `x >= a = (p^2 - 1)/6` every gear `g <= p` has `x / g >= (p^2 - 1)/(6p) > p/6 - 1`, so every gear has struck at least `2 floor(x/g) - 1 >= p/3 - 3` columns below `x`: inside the section no gear is in the state \"not yet engaged\" ... So E6/E7-type arguments, which locate the FIRST strikes of each gear, say nothing about the section". Stops at L99-100: "the gears above `l_p` are sparse in it, at most 2 strikes each."
6. **Section openings are twins; step 8 as a run at `a`** (L41-45, C3 L201-204, C4 L213-217): "Below `b` a column is open under `{5..p}` iff both its members are `p`-rough, and a number below `p'^2` that is `p`-rough is 1 or a prime ..., so the section's open columns are exactly its twin prime pairs ... Since `a` is struck, that is: **no run of length `l_p` starts at column `a`.**" Stops at L218-222: "**Stop line:** ... the position form of step 8 is R4.d.i.a's measured object in other words, and it is not re-derived here."
7. **Forced gears and the forced class** (L67-72, C5 L226-231): "Every column `y = r_U (mod M_U)` has the forced gears striking the same offsets as at `x_min`; if `y < x_min` the run fails at `y`, and the reason is an offset that at `x_min` was struck only by non-forced gears and at `y` is struck by none"; "This is the only inequality on positions the construction offers, and it is empty whenever `M_U > x`". Stops at L229-231: "which says only that `M_U` exceeds `x_min` there."
8. **Capacity bounds** (L108-110): "each gear strikes at most `2 ceil(l/g)` offsets, at most one per class when `g > l`". Stops at L109-110: "bound LENGTH and are the Jacobsthal-type argument: noted, not re-derived."
9. **Nesting across engines** (L281-284): "a first realisation of the smaller engine is lengthened in place by the added gears (C2 and E7's \"lengthen\"), and the added gear also creates earlier first realisations at some levels". Stops at L284: "which is the full-period failure of \"never precede\" that r69 recorded."
10. **The m41 record is not the fusing word's first copy** (L363-366): "the gear 41 has one admissible residue in 41, and the first admissible realisation among the word's copies is `3.6 x` later". Stops there.
11. **A run is a residue vector** (L489-493): "a run is a residue vector, the vector's CRT image is the column, and the same vector's copies sit at every `x + t P`. Which vector is realised first is the order of the CRT images of the realising vectors, and that order has no structure the maps show". Stops at L491-493.
12. **The attempted lower bound** (L546-551): "A lower bound on `x_min(p, l)` from the construction would have to bound the least element of a residue class `r_C mod M_C` from below. There is no such bound ... The one inequality available, C5, is `x >= r_U`, and at every measured row `r_U = x`." Stops at L547-549.
13. **The exact obstruction** (L553-560): "Take the gears `5, 7, 11, 13, 17` with teeth `+-1, +-1, +-2, +-6, +-1` ... It has two classes per gear at a fixed distance and one free phase per gear, so the covering instrument, the CRT description of `x_min`, C1, C2 and C5 hold for it verbatim, and it strikes every column of the section of the cut 17 (columns 49..59) ... So no argument that uses only the gears' sizes and the two-classes-per-gear structure can prove `L_a(p) < l_p` even at `p = 17`; the argument must use `u_g = 6^{-1} mod g`". Stops at L559-560.
14. **The six unkillable cuts** (L566-569): "at those six cuts step 8 is a fact of every two-tooth engine with those gears (the cover problem over the teeth is unsatisfiable), so no real-teeth mechanism is needed there; at 17, 29 and from 37 on the real teeth are the whole content." Stops at L569.
15. **No bound from counts** (L573-578): "What is not available is a lower bound on a position, because the construction fixes residues and a residue is not bounded below." Stops at L578-579: "The step is therefore ROOT in position form as it is in count form".

---

# 5. research/proof/flank_walk.md (lines 1-632, whole file)

Header facts: "Branch R3.h.i - THE FLANK BRICK: the two-sided walk from a tooth" (L1); parent R3.h (`research/proof/ends_or_middles.md`) (L3). Scripts in `research/anchor235/r44/`; results untracked (L13-14). "No sampling anywhere." (L169)

## a. OBJECTS

1. **Machine, period, next prime** (L22-23): "Machine `M = {5..q}`, gears the primes `5 <= g <= q`, `u_g = 6^{-1} mod g`, teeth `+-u_g`. Period `P = prod_{g <= q} g`. `q'` = the next prime after `q`."
2. **Short arc and long arc** (L23-25): "`d_g = 2 u_g mod g`; `a_g = min(d_g, g - d_g)` is the gear's **short arc** and `g - a_g` its **long arc** (`3 a_g = g -+ 1`; kill-spacing law)."
3. **Opening** (L27): "a column no gear of `M` strikes."
4. **Junction** (L28-29): "an opening `x` of `M` that is also a **tooth of `q'`**: `x = +u_{q'}` or `x = -u_{q'} (mod q')`. Both teeth are used throughout."
5. **Flanks, span, two-sided stretch** (L30-33): "`L^+(x)` = (next opening of `M` above `x`) `- x` and `L^-(x)` = `x -` (previous opening of `M` below `x`). They are the two consecutive gaps of `M` at `x`; `S = L^- + L^+` is the **span** and the two-sided stretch is the blocked run `(x - L^-, x + L^+)` minus the single opening at `x`."
6. **Buckets** (L34-36): "The **forward bucket** `b_g^+(x)` = distance from `x` to gear `g`'s next tooth above `x`; the **backward bucket** `b_g^-(x)` = distance to its previous tooth below. Both are `>= 1` because `x` is open."
7. **Strike table, smallest-striker word, depth profile** (L37-39).
8. **The pair statement in this language** (L41-42): "`S <= F(M) + q'` at every junction".
9. **The flank brick** (L4-10): "`F = flank + letters + flank` with only the two flanks free"; "a flank is a walk - from a junction column `x`, walk in the old machine `M = {5..q}` to the next old opening, backward (length `L^-`) and forward (length `L^+`)."
10. **The both-sides bar** (L200-202): "a gear can act on both flanks only if `a_g <= S - 2`, i.e. `g <= 3(S-2) + 1`."
11. **The umbrella bar** (L204-206): "`g - a_g >= S + 2` for every gear that misses the stretch."
12. **The anchor coupling** (L212-214): "Openings sit in three classes mod 5 (`{0, 2, 3}`; the teeth are `+-1`). Since `x`, `x + L^+` and `x - L^-` are all openings, the pair `(L^-, L^+)` is coupled mod 5".
13. **The three bands** (L241-247): I `g - a_g < S + 2` "must strike"; II `a_g <= S <= g - a_g - 2` "may strike, at most once per side"; III `a_g > S` "at most one strike in the whole stretch".
14. **Shared gears** (L231): "gears striking both flanks".
15. **Layer nest, `k_g`** (L335-336): "`k_g` = pieces of the flank at layer `g`"; "closed by", "pieces joined".
16. **The L4 certificate and its loss** (L428-430, L440): "Re-phasing one gear `q0` so that a tooth lands on `x` turns `M` into a translate of itself, so the blocked run through `x` in the re-phased machine is a genuine gap of `M`"; "loss `= S - cert`".
17. **The window and its two junctions** (L176, L396-398): columns `q//6 + 1 .. (q'^2-1)/6`; the bottom junction "the column of `q'` (present iff `q'` is a member of a twin pair)" and the top junction "the column of `q'^2` (present iff `q'^2 - 2` is prime, which is W.a's SQUARE GATE)".
18. **`d_0` and the wrap pair** (L182, L325): `d_0` = 3, 3, 5, 5, 5; "the twin-Bertrand instance of the pair statement, which sits at `x = 0` with flanks `(d_0, d_0)` and correlation `+1`".
19. **`G_miss(x)`** (L502-503): "the smallest gear that strikes no column of the two-sided stretch at `x`."
20. **(PS-walk) and (H)** (L488-489, L507): "For every machine `M` and every opening `x`, the two-sided walk from `x` has `L^-(x) + L^+(x) <= F(M) + q'`"; "at every opening `x`, `(2/3) G_miss(x) <= F(M) + q'`".

## b. EXACT LAWS

1. **The arc identity** (L188-196, L530-531): "`b_g^+(x) + b_g^-(x) in {a_g, g - a_g}` for every gear g and every opening x". Status: "CONFIRMED and proved in one line" (L140); "0 exceptions in 10,341,945 (opening, gear) pairs"; "Tool: L6 + kill-spacing".
2. **The both-sides bar** (L200-203, L532-533): `a_g <= S - 2`. Status: "Proved from 1"; "0 exceptions in 4,048,942 junction-gear cells".
3. **The umbrella bar** (L204-207, L534-536): `g - a_g >= S + 2` for a missing gear; equivalently `S <= min_{g misses} (g - a_g) - 2` (L381-382). Status: "Proved from 1; the umbrella fact"; "0 exceptions; attained with slack exactly 2 at every machine and every window rung".
4. **Band I strikes** (L245-249, L537-538): "band I's 1.0000 is proved, not measured"; "100.00% of 2,281,412 cells at m23 and of every one of the 18 deep window rungs".
5. **Opposite teeth at a shared gear** (L237-239): "For a shared gear the two nearest strikes are always on **opposite** teeth (that is what `b^+ + b^- =` an arc says); the arc used is the short one at 691,957 of 1,332,987 shared cells at m23 (51.9%)." (The scorecard at L142 writes "short arc 52.0%, long arc 48.0% at m23".)
6. **The anchor coupling of the pair** (table L216-222, L539-542): "`L^+ = 1 (mod 5)` forces `L^- = 0, 2, 4 (mod 5)`; `L^+ = 4` forces `L^- = 0, 1, 3`; `L^+ = 2` forbids `L^- = 4`; `L^+ = 3` forbids `L^- = 1`; `L^+ = 0` free. 0 exceptions in 8,354,745 period openings and 462,727 window openings. With gear 7: 931 of 1,225 pair classes mod 35 admissible, 0 exceptions." Status: "a corollary of the anchor's three open classes, order 0" (L229).
7. **Exchangeability** (L301-303, L543-545): "`(L^-, L^+)(-x) = (L^+, L^-)(x)` and junctions map to junctions. 0 exceptions in 235,470 junctions".
8. **The junction theorem** (L312-315, L546-548): "Over the period of `M + q'` the multiset of flank pairs `(L^-, L^+)` at junctions is exactly the multiset over all openings of `M`, each with multiplicity 2. In particular `max_{junctions} (L^- + L^+) = F_2(M)` exactly". Status: proved (CRT, L307-310); measured in one `M`-period "`|mean difference|` at most 0.49 s.e. at m11..m23, no consistent sign".
9. **Column 0** (L324-328): "`q'` never strikes column 0"; the wrap pair `(d_0, d_0)` "is realised at 0, 1, 62, 959 and 15,107 junctions of m11..m23".
10. **The window's two junctions** (L396-399, L549-550): "0 mismatches over 152 rungs; 28 bottom junctions, 42 top junctions, 70 in all, and 0 of any other kind."
11. **The top junction is the square walk** (L403-408, L551-552): "Flanks at the `q'^2` column under `{5..q}` equal the two-sided walk from `q'^2` under `{5..q'}`. 0 mismatches of 42." Reason given: N-W5.
12. **The bottom junction carries `d_0`** (L409-413, L553): "`L^- = u_{q'} = round(q'/6)` at all 28 occurrences".
13. **The pair statement at junctions** (table L256-262, L554-556): "0 violations at 583,881 period junctions (slack 9, 12, 12, 17, 26) and at 70 window junctions; and over all window openings `max S <= F_W + q'` at 152 of 152 rungs" (window slack "min 54, median 446, max 928", L416). Status: measured.
14. **Maximum span over junctions in one period** (L145, L264-266): "equals `F_2(M)` at m11, m13, m17, m19 and is `F_2 - 2` at m23". Status: measured.
15. **The L4 certificate** (table L432-438, L557-558): "Loss `<= q'` at every junction with `S >= F - 4`: 0 exceptions in 1,034 cells"; max loss 4, 6, 12, 13, 18 against `q'` = 13, 17, 19, 23, 29. Status: measured. As written, the certifying gear at the worst cell is "11, 5, 13, 17, 17 - the top gear at none of the five" (L441) and in the scorecard "not the top gear at 4 of the 5 worst cells" (L153).
16. **Band II and band III rates** (L246-252): band II 0.7273, 0.7312, 0.7562, 0.7646, 0.7791 at m11..m23; in the window "constant at 0.796 +- 0.004 across a factor of 17 in `q`"; band III in the window "0.3588 falling to 0.1843". Status: measured.
17. **Junction strike census at m23** (L231-236): shared gears mean 2.431 (max 7); "96,607 of 548,411 junctions (17.6%) have **no** gear acting on both sides, and 282,098 (51.4%) have every gear striking"; mean depth "12-22% deeper than the machine average".
18. **The correlations** (table L285-291; L419-422): junction `r` = -0.3190, -0.0754, -0.0516, -0.0399, -0.0438; all openings -0.1177, -0.0622, -0.0398, -0.0421, -0.0453; within `x mod 35` -0.0714, -0.1180, -0.1105, -0.1025, -0.0892; window raw +0.0479 over 462,727 openings, detrended -0.0233. Status: measured.
19. **The ends of the maxima** (L280-281): "At all five maxima the outermost blocked column of each flank is held by a gear at or below 13." Status: measured (5 of 5).
20. **The flank recursion** (L349): "20 of 20 flanks in the top ten are themselves fusions, closed by 17, 19 or 23, joining 2 or 3 pieces". Shared gears at the top ten: "six or seven of the seven gears strike both flanks; the largest shared gear is 23 at nine of the ten" (L356-357). Status: measured at m23.
21. **The inverse-shape test** (table L367-372; L374-378): "`L^+ <= b_(1) + b_(2)` fails at 62.4% of m23 junctions"; "at 705 junctions of m23 the sum of **every** bucket in the machine is still below `L^+`"; "`L^+ >= b_(1)` also fails (48,293 times at m23)"; two-sided "needs `k = 7` at 22 junctions of m23". Status: measured.
22. **Recomputed ladder** (L181-182): "`F(M)` = 7, 11, 18, 25, 34 and `F_2(M)` = 11, 16, 25, 31, 39 at m11..m23".

## c. UNEXPLAINED REGULARITIES

1. Band II's participation rate "constant at 0.796 +- 0.004 across a factor of 17 in `q`" (L250-252, L462-463, L573). No mechanism given.
2. The anti-correlation of the two flanks: "conditioning on `x mod 5` leaves it unchanged, and conditioning on `x mod 35` **doubles** it" (L295-297); "the anti-correlation is neither" L6's nor the anchor's (L626-627). No mechanism given.
3. The pair statement `S <= F(M) + q'`: 0 violations at 583,881 period junctions and 152 of 152 window rungs (L554-556). Not proved.
4. The L4 certificate loss `<= q'`: 0 exceptions in 1,034 cells, with "`max loss / q'` runs 0.31, 0.35, 0.63, 0.57, 0.62 ... its margin is not shrinking" (L442-443). Not proved.
5. "At all five maxima the outermost blocked column of each flank is held by a gear at or below 13." (L280-281). Recorded as "the same signature R3.h found"; no mechanism.
6. 20 of 20 top-ten flanks at m23 are 2- or 3-piece fusions closed by 17, 19 or 23 (L349). No mechanism given.
7. The maximum span over junctions inside a single period of `M` equals `F_2(M)` at four of five machines (L265-266). (The junction theorem gives equality over the period of `M + q'`; the single-period fact is measured.)
8. The short arc is used at 51.9% of shared cells at m23 (L238-239). No mechanism given.

## d. OWNER'S WORDS

1. L6-10: "The observation that spawned this branch is the owner's reading of that answer, recorded as W5 in `research/proof/the_wall.md`: bricks and mortar are proved objects (merge law, chain law, kill-spacing, the bare-word cap); **the one unfitted brick is the flank**, and a flank is a walk - from a junction column `x`, walk in the old machine `M = {5..q}` to the next old opening, backward (length `L^-`) and forward (length `L^+`)." Followed through: the whole branch. What happened: "The flank brick has been taken apart two-sidedly at every junction of m11..m23 and at every window junction of `q` = 59..997" (L600-601); "the flank brick cannot be fitted by finding structure in the junction; the pair statement is the whole of it" (L607-608); the branch "names the lowest-order unproven interaction, (H)" (L610-611).
2. The brief (author not named), L498-500: "The chain law and neighbour-of-hit act on `M + q'` and are therefore **not** available to the old walks - a correction worth recording, since the brief expected neighbour-of-hit to bear on `x +- 1`." Outcome as quoted.

## e. CLOSINGS

Dead ends list (L617-632), "do not re-enter":

1. **"The junction as a special opening."** Class (ii): "Proved impossible (2.3). No measurement conditioned on \"`x` is a tooth of `q'`\" can differ from the same measurement over all openings, over the true period." (L619-621). Also L568-570: "It also closes, before it is opened, any programme that hopes to prove the budget inequality by exploiting the junction condition."
2. **Neighbour-of-hit on the old walks** (L621-622): "This also kills the idea of using neighbour-of-hit on the old walks: that law acts on `M + q'`, not on `M`." Class (ii), by the same argument.
3. **"Bucket statistics as a length bound."** Class (i): "The required number of buckets grows with the machine and at 705 m23 junctions no number suffices (2.5). This is the order-one ceiling of W.a met two-sidedly." (L623-625)
4. **"L6 as a joint pin on the two lengths."** (L626-627): "L6 is per gear. It gives the two bars and nothing more; the joint coupling that exists is the anchor's, and the anti-correlation is neither." Closed by the argument at L209-210 ("the identity is per gear, and the walk length is the first offset every progression misses").
5. **"The raw window correlation as evidence of dependence."** Class (i): "It is +0.048 and it is the twin density trend; only the detrended value (-0.023) is about the pattern." (L628-629)
6. **"Restricting the pair statement to junctions to make it easier."** Class (ii) with an instance: "Same statement, by the junction theorem, and the maximum is already attained at a junction inside a single period at four of the five machines." (L630-632)

Other closings:

7. **F5 "L6 pins nothing jointly": REFUTED** (L144). Class (i): "`L^+ = 1 (mod 5)` forces `L^- = 0, 2, 4 (mod 5)`; 24 of the m23 `L^+` values have a proper support".
8. **F6 second clause (max over junctions strictly below `F_2` in one period): REFUTED** (L145). Class (i): "max span over junctions **equals** `F_2(M)` at m11, m13, m17, m19 and is `F_2 - 2` at m23".
9. **The anchor coupling** (L228-229): "It is a corollary of the anchor's three open classes, order 0, and is filed as such." Closed by that label (in-repo); and "it is measured to be NOT the source of the anti-correlation" (L576-577).
10. **The arc identity** (L195-196): "it is a tool, named once." **The umbrella bound** (L385-388): "it is a tool, and the census is the finding. It does not bound `S` uniformly, for the reason node 5g already gives: which gear is the smallest that misses is not controlled, and it grows with the machine." Closed by citing node 5g.
11. **(H), the joint miss statement** (L510-515): "it is the same unbounded-order covering statement W.a named for the one-sided walk (`L < d`). It is not reachable by composing the pairwise laws: band II's participation is a rate, and node 5g's hinge result already shows the relevant gear falls as the machine grows at fixed length. So the first unproven interaction on this brick is **the joint miss statement (H)**, and it is the two-sided form of the wall's face A." Class (iii) (in-repo labels: W.a's statement, face A), with "is a rate" as part of the reason.
12. **The flank as a length lever** (L613-615): "It is not a length lever, and the branch says why: the bottom of the machine is forced to strike, the top is nearly inert, and the length is decided by a band whose participation rate is constant in `q` and whose members needed grow without bound."
13. **Column 0** (L331): "The junction restriction therefore does not weaken the obstruction by one bit."
14. **The extra depth of the stretch** (L235-237): "which is neighbour-of-hit again (the stretch is conditioned on being blocked)". Closed by that in-repo label.
15. **Known items** (L157-160, L594-596): "Not new, named once and not re-derived: the tooth rule, kill-spacing and umbrellas; L6 and L4 of `pair_statement.md`; the merge law; the gear-5 lock; the suppression law's phenomenon; W.a's `L < d` and N-W5; R3.h's `F = flank + letters + flank`; node 5g's hinge."

## f. LOOSE ENDS (within this document)

1. **(H)**: "at every opening `x`, `(2/3) G_miss(x) <= F(M) + q'`" (L507); "Everything below (H) is proved" (L509-510). Not proved; nothing later in the document attacks it.
2. **(PS-walk)** (L488-489). Not proved.
3. Band II's constant rate 0.796 (L250-252): no mechanism, not followed further.
4. The source of the flank anti-correlation: "The suppression is not a residue artefact - the residue structure was partly *masking* it." (L297). Not followed further.
5. The L4 certificate's margin: "the certificate's loss is a statement about where one gear's sole columns sit, and its margin ... is not shrinking with the machine." (L525-526). Not followed further.
6. The flank recursion: "`F = flank + letters + flank` recurses one level down" (L352); "the recursion bottoms out only at the gears 5 and 7 that end every long walk" (L480-481). No statement or bound is drawn from the recursion. The layer-nest table shows four of the ten junctions (L340-347).
7. The window's junction classification "links R3.h, W.a/W.t and node 1e into one object" (L585-586); "this branch supplies its second side" (L407-408). No further use here.
8. The bottom junction: "the twin-Bertrand quantity is literally one of the two flanks of the window's own bottom junction" (L521-522). Not followed further.
9. The ends of the maxima held by a gear at or below 13 (L280-281). Not followed further.

## g. CONSTRUCTION ARGUMENTS

1. **The arc identity** (L188-192): "The tooth of `g` immediately above `x` and the tooth immediately below are *adjacent* teeth of `g`, so their separation is one of `g`'s two arcs, and that separation is `b_g^+ + b_g^-`." Stops at L209-210: "Nothing else is forced. In particular the two lengths are *not* pinned to each other: the identity is per gear, and the walk length is the first offset every progression misses."
2. **The both-sides bar** (L200-202): "If `g` strikes a column of the forward flank and a column of the backward flank then `b_g^+ <= L^+ - 1` and `b_g^- <= L^- - 1`, so `a_g <= b_g^+ + b_g^- <= S - 2`". Did not stop (proved).
3. **The umbrella bar** (L204-206): "If `g` strikes nothing in the two-sided stretch then `b_g^+ >= L^+ + 1` and `b_g^- >= L^- + 1`, so the arc containing `x` is `>= S + 2`, and since the short arc is the smaller one, `g - a_g >= S + 2`". Stops at L387-388: "It does not bound `S` uniformly ...: which gear is the smallest that misses is not controlled, and it grows with the machine."
4. **The anchor coupling** (L212-214): "Since `x`, `x + L^+` and `x - L^-` are all openings, the pair `(L^-, L^+)` is coupled mod 5". Stops at L228-229 ("order 0, and is filed as such") and L295-296 ("The anchor coupling does **not** explain the anti-correlation").
5. **The junction theorem** (L307-315): "The first condition lives modulo `P = prod_{g <= q} g`; the second modulo `q'`, which is coprime to `P`. Over one period of `M + q'` (length `P q'`) every opening class mod `P` occurs `q'` times, of which exactly two are teeth of `q'`. Therefore ..." Stops at L314-315: "the pair statement at junctions IS the pair statement."
6. **Neighbour-of-hit cannot act on the old walks** (L320-322): "the neighbour-of-hit law, which governs `x +- 1` relative to a `q'`-hit, acts on the machine `M + q'`, not on `M`: it changes which columns are open *after* `q'` is added and cannot change the old walks at all."
7. **Column 0 is never a junction** (L324-331): "`q'` never strikes column 0 (the shield: `q'` divides the midpoint `6*0`) ... It recurs verbatim: the CRT translate `x = 0 (mod P)`, `x = +-u_{q'} (mod q')` is a junction with the same flanks ... The **only** difference at column 0 is that `q'` is at zero phase there too, which is a codimension-one extra condition on a point that already has every gear of `M` at zero phase". Stops at L331.
8. **Exchangeability** (L301-303): "`x -> -x` maps openings to openings and junctions to junctions (`+-u_{q'}` swap), and swaps the flanks ... So the pair distribution is exactly symmetric and any asymmetry in a measurement is sampling."
9. **Sharing is forced from below and permitted from above** (L358-361): "The sharing is forced from below by the umbrella bar (band I must strike, and a band-I gear whose one arc is shorter than each flank strikes both) and permitted from above by the both-sides bar (`a_g <= S - 2`); between the bars, band II shares at a rate that is constant in `q`." Stops at the rate.
10. **The window has at most two junctions** (L392-394): "Inside the window both members of an opening are prime, so a member divisible by `q'` must **be** `q'` or `q'^2` (a larger multiple of `q'` has a cofactor `>= q'`, putting it above the window)." Did not stop.
11. **The top junction is the walk from a square** (L403-406): "The reason is N-W5: `q'` strikes no other column within its arc, so adding it changes no opening of the stretch." Did not stop.
12. **The bottom junction's backward flank is `d_0`** (L409-412): "the previous opening of `M` is column 0 itself, because every column strictly between 0 and the first prime above `q` has a member with a factor `<= q`." Stops at L412: "the twin-Bertrand quantity of node 1e."
13. **The re-phasing certificate** (L428-430): "Re-phasing one gear `q0` so that a tooth lands on `x` turns `M` into a translate of itself, so the blocked run through `x` in the re-phased machine is a genuine gap of `M`." Stops at L442-443: "the certificate covers the pair statement at every junction with content, but its margin is not shrinking."
14. **Why no bucket statistic bounds the walk** (L463-468): "the two-sided stretch is covered by a bottom that is forced, a top that is nearly inert, and a middle whose participation rate is constant - and the length is decided in the middle. That is why no bucket statistic bounds the walk: the bucket vector is the state of the bottom (gear 5 or 7 is the nearest tooth most of the time), while the length is decided by which of the band-II and band-III gears happen to align, and the number of them needed grows with the machine". Stops there.
15. **From the umbrella bound to (H)** (L502-510): "The umbrella bound is exact and tight: `S(x) <= (G_miss - a_{G_miss}) - 2 ~ (2/3) G_miss`. The record's own `F(M)` obeys the same bound with its own missing gear. So PS-walk would follow from (H)". Stops at L510-512: "Everything below (H) is proved; (H) itself is a joint statement about `pi(q)` gears - it says the gears below a threshold cannot all strike the stretch - and it is the same unbounded-order covering statement W.a named for the one-sided walk (`L < d`)."
16. **The flank recursion** (L349-354, L477-482): "*a flank of a record of `M + q'` is itself a record-shaped object of `M`, made at ITS top layers*, and `F = flank + letters + flank` recurses one level down"; "the recursion bottoms out only at the gears 5 and 7 that end every long walk". Stops at L482.
17. **The column-0 configuration** (L517-519): "At `x = 0` every gear of `M` is at zero phase: `b_g^+ = b_g^- = u_g` for all `g`, the flanks are `(d_0, d_0)`, and the mirror makes the correlation `+1`." Stops at L522-526 (the other junctions "carry a weaker version of it").
18. **The window correlation's sign** (L419-422): "The cause is the twin-density trend across the window (gaps near `q'^2` are longer than gaps near `q`), and it is not a property of the pattern". Stops at the detrended value.

---

# Item counts

Counts are of the numbered items under each letter in each section above.

| document | a objects | b laws | c regularities | d owner's words | e closings | f loose ends | g construction arguments |
|---|---|---|---|---|---|---|---|
| 1 engine_laws_m37.md | 20 | 13 | 7 | 0 | 15 | 8 | 7 |
| 2 exhaust_1.md | 20 | 22 | 4 | 6 | 13 | 11 | 14 |
| 3 failure_anatomy.md | 30 | 50 | 12 | 6 | 34 | 14 | 34 |
| 4 first_realisation.md | 20 | 23 | 9 | 4 | 20 | 10 | 15 |
| 5 flank_walk.md | 20 | 22 | 8 | 2 | 15 | 9 | 18 |
| total | 110 | 130 | 40 | 18 | 97 | 52 | 88 |

Note on letter d: of the 18 items, 7 are attributed to the owner by the documents themselves (the 6 in exhaust_1.md and item 1 in flank_walk.md). The 6 in failure_anatomy.md are recorded there as "Asked ..." or as ideas answered, with no asker named. The 4 in first_realisation.md and item 2 in flank_walk.md are attributed to "the brief" or the parent document, with no author named.

LANE 08 COMPLETE
