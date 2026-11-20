# research/proof/ladder_closure.md

## Objects

1. **Machine and next gear**: "`M` a machine with gears `5..y`, period `P`, `N` openings, cyclic gap sequence. `q'` the next gear, `c = 6^{-1} mod q'`, `d = 2c`." (L24-25)
2. **Letters and word length**: "Letters `PAD / UP / DOWN / BAD` and legality as in `branching_identity.md` 0.1; `L(M)` the longest realised legal word, `J_max = L + 2`." (L25-26). "`L_pad` is the longest realised legal word using at least one PAD letter, so that `L = max(L_bare, L_pad)`." (L196-197)
3. **Dictionary** `D_K^#(M)`: "the multiset of realised `K`-windows of consecutive gap **sizes** (with multiplicity, one entry per opening of `M`)." (L28-29); as data "a pair `(win, mult)`" (L118-119).
4. **`K_m(M -> q')`**: "the largest number of consecutive old gaps spanned by `m` consecutive new gaps" (L29-30); "the exact depth the closure step must be given for a depth-`m` output" (L323-324).
5. **The closure step**: "given `D_K^#(M)` and `q'`, for every distinct window `w = (g_1..g_K)` with multiplicity `mult(w)` and every phase `z in Z_{q'}`, mark the opening at offset `o_i = g_1 + ... + g_i` struck iff `o_i + z = 0 or d (mod q')`; if `o_0` is unstruck the pair `(w, z)` is one opening of `M + q'`, and the first `m` new gaps at it are the successive differences of the unstruck offsets." (L32-36)
6. **Loss, over0, mmin, kmax**: "The number of pairs that do not [reach `m` new gaps] is the **loss**; `loss = 0` certifies the step." (L38-39); "`over0` (pairs whose FIRST new gap could not be determined - the fatal one), `mmin` (the depth every pair can complete: the largest `m` with `loss = 0`), `kmax` (`K_m` ...)" (L132-135).
7. **Order distribution `n_J`, per-depth extremes `Q*_J`, chain counts `C_r`** with "`C_r = W_{r-1} + Z_{r-1}`" from "the legal-word and all-pad counts" (L186-194); `F_j` ladder (L158, L172); `S`, `Var(order)`, "the teeth-free floor" (L217), floor formula "`2(q'-4)/(q'-2)^2`" (L564).
8. **Budget and slack**: "`F(M + q') <= F(M) + q'`, and the slack `F(M) + q' - F(M + q')`" (L74-75).
9. **Span-bounded dictionary `V_S(M)`**: "the multiset of opening patterns of `M` inside `[x, x + S]`" (L390).
10. **Span-threshold prune, `theta`**: dropping every row whose "whole stored window ... spans less than `theta`" (L411-414); "`theta = F(M) + 1`" (L417).
11. **Depth spend `c(q')`**: "given `K`, it returns `mmin(K)`, and since `K = K_{mmin}` the spend is exactly `K_m - m`." (L355-356)
12. **Truncated form**: "the depth-`K` floor is `max_{J <= K} Q*_J`" (L103, L513) and the upper bound "`max_{2 <= J <= J_max} F_J(M)`" (L525).
13. **The record's composition**: "**flank + alternating letters (pads transparent) + flank**, with both flanks BAD" (L250-251).

## Laws, each with its status

1. **The closure step is exact when `loss = 0`** ("the parent's Theorem 5, made into a machine", L32-39); gate identities "`sum mult = N`, and `sum mult(new) + loss = (q' - 2) N`" (L41).
2. **Validation from m23's period** (table L156-160): `F = 43, 58, 88` at m29, m31, m37 with loss 0 and over0 0; gates listed L171-197: `F_j` rows, "`sum m` at every rung equals `(q' - 2) N(M)` exactly" and "`sum v m` equals the period" (L175-177); individual multiplicities and absent sets at m29, m31 "Every one exact" (L178-181).
3. **m37 spectrum**: "`|Spec| = 75` and the absent set `{73, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 86, 87}` - **exactly the thirteen holes `cov_spectrum.md` 0a records for m37**" (L182-185).
4. **`31 -> 37` exact**: "`n_J(31 -> 37) = 205,591,124,261 / 12,223,428,142 / 114,732,724 / 70,532 / 216`" with "`sum_J J n_J = 230,382,461,925 = 37 N(m31)`" (L209-210); "`Q*_J(31 -> 37) = 58, 68, 85, 88, 68`" (L211); `C_r(31 -> 37)` and "`n_J = C_{J-1} - 2C_J + C_{J+1}` reproduces the five `n_J` above exactly - the parent's identity, verified at a rung it could not reach" (L214-216); "`F_7(29) = 92`, `F_8(29) = 97`, `F_7(31) = 104`, `F_8(31) = 110`" (L218).
5. **Record witnesses** (table L228-239): `(23, 10, 10)` BAD UP UP; `(18, 10, 30)` BAD DOWN BAD; `(11, 12, 37, 28)` BAD DOWN PAD BAD.
6. **Extended ladder** (table L261-267): `F = 34, 43, 58, 88, 91`; "Measured: `L = 2, 1, 3, 3, 2` and `L_pad = 1, 1, 1, 2, 2` at m19, m23, m29, m31, m37 ... with `L_bare = 3, 3, 1` at the top three" (L273-275).
7. **Order distribution and extremes at all rungs** (table L281-287), exact; "The `31 -> 37` and `37 -> 41` rows are new." (L289)
8. **Budget slack** (table L303-309): slack 14, 20, 16, 7, 38; "No violation at any rung." (L311). Status in section 8: "`F(M + q') <= F(M) + q'` | 5 of 5 ... | measured, no violation" (L619).
9. "`K_1 = J_max` at all five rungs, as the record law requires." (L340)
10. **`K_m` does not grow with the rung at fixed `m`**: "`K_1 = 3, 5, 5, 4` at `23->29, 29->31, 31->37, 37->41`" (L348-351); section 8 "measured, 0 exceptions" (L615).
11. **Depth spend** (table L358-364): "A rung costs two to six units of depth ... and returns three to five" (L366-368). Measured (L616).
12. **Dictionary sizes** (table L372-377; L379-383): e.g. `|D_12(m29)| = 34,357,093`; ratio per unit of depth at m29 "falls from 2.30 ... to 1.73 ... to 1.50".
13. **Span-bounded closure**: "`V_S(M)` ... is therefore **exactly closed** under the rung step, with `loss = 0` by construction" (L390-392), "proved (4.3) + verified" at 3 rungs (L617; L394-396). "**`|V_100(m23)| = 6,819,348` against `N(m23) = 7,952,175`**" (L399-400).
14. **Prune lemma**: "If the whole stored window of a row spans less than `theta`, then no sub-run of it spans `theta` or more, so that row cannot be the ancestor of a gap of size `>= theta` at ANY later rung." (L411-414); "proved (4.4) + verified" at 4 rungs (L618). Pruned ladder table (L424-430): at m41 "**186**" windows, mass "2,656 of 8,499,244,879,125".
15. **`F(41) = 91` exact**: "`Q*_J(37 -> 41) = 88, 90, 90, 91`" (L445-449); "`n_J(37 -> 41) = 8,065,074,943,615 / 432,481,162,322 / 1,688,770,136 / 3,052 / 0`" (L456); `C_r(37 -> 41)` and "`n_4 = C_3 = 3,052`" by two routes (L461-465). "a gate, not a discovery - but the route is new" (L451).
16. **The stopping inequality**: "`K_0 >= J_max(r) + sum over the intervening rungs of c(q')`" (L478-480).
17. **Truncated form**: lower bound table at `37 -> 41` (88, 90, 90, 91; L516-518); "`F(M + q') <= max_{2 <= J <= J_max} F_J(M)`" and "the interval is `91 <= F(41) <= 180` with the budget 129 strictly inside it" (L524-528).
18. **Functionals along the ladder** (table L564-570): `W_1/N`, `W_2/N`, `W_3/N`, `Z_1/N`, `S`, `Var(order)`, floor, `Var - floor`; "`Var - floor = 2S/(q'-2)`" (L577).
19. **"What holds without exception" table** (L610-622): eleven statements with count and status (exact / measured / proved).
21. Cited corpus: ladder "`5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161` at `y = 7 .. 59`" (L71-72); SAT lower bounds "`F(61) >= 171`, `F(67) >= 175`, `F(71) >= 185`, no upper bound past m41" (L531-532).

## Regularities whose mechanism is open

1. **The `Q*_J` peak sits at `J <= 4`**: "The peak is at `J <= 4` at all five rungs, including both rungs where `J_max = 5`." (L294-295); status "measured" (L620); named as the child "open" (L710-712). A reason in words for the collapse is given (the flank envelope, L552-554) and is open.
2. **`F(M + q') <= F(M) + q'`**: 5 of 5, "measured, no violation" (L619). mechanism: open.
3. **`K_m` tracks `J_max` and not the rung**: "on machines with `2.1e8`, `6.2e9`, `2.2e11` and `8.5e12` gaps: ordered by `J_max`, not by the machine" (L348-350). Measured, mechanism: open.
4. **`K_m - m` grows slowly** (L344-347): reason in words (merges), no law.
5. **The spend is the same at every input depth tried on a rung**: "four input depths at `23 -> 29` all spending 5" (L616; L361).
6. **`L_bare` stays at or below 3 while `L_pad` climbs**: "the bare part stays at or below 3 and the padded part climbs 1, 2, 2" (L275), tied to "docs/proofs/12's `L_bare` cap and docs/proofs/10's open rider" (L276).
7. **`W_1/N` is not monotone**: "falls by a factor of 4.8 from `29 -> 31` to `37 -> 41` while `q'` grows by only 32% - **much faster than `1/q'`** - and then RISES again at `41 -> 43`" (L572-574); "`Z_1/N` ... does the same" (L576-577). mechanism: open.
8. **`W_3/N` rises while `W_1/N` and `W_2/N` fall** (L579-582). mechanism: open.
9. **`Var - floor` falls at every rung measured** (L577-579).
10. **The record is a very rare event**: "of the `8,499,244,879,125` gaps of m41, exactly **3,052** are fourfold fusions, and the record `F(41) = 91` is one of them" (L297-299).
11. **Dictionary growth**: "The ratio at fixed `K` grows with the rung while the ratio in `K` at fixed machine falls" (L586-588).
12. **The slack's jumps**: 14, 20, 16, 7, 38 (L311-317). A cause is stated ("a race between the record's depth and the gear spacing"); when the record's depth increases is not explained ("entirely a question about **when the record's depth increases**", L547-548).

## Construction arguments

1. **Span is conserved by fusion, so the span-bounded set is closed.** "the span of `m` new gaps equals the span of the old gaps they fuse, so 'the input window ran out' and 'the next new gap would leave the span cap' are the same event." (L388-390).
2. **A short window cannot be the ancestor of a long gap.** "If the whole stored window of a row spans less than `theta`, then no sub-run of it spans `theta` or more, so that row cannot be the ancestor of a gap of size `>= theta` at ANY later rung." (L411-413).
3. **Both flanks of a record must be BAD.** "they must be, or they would strike an endpoint and the fusion would not stop there." (L251-252; L556-557; "forced", L621). No further step.
4. **`K_m - m` counts merges.** "`K_m - m` counts the MERGES inside a run of `m` new gaps, and a longer run has more chances to merge, so nothing depending on `J_max` alone can bound it." (L343-344). Ends with "What survives is that it grows **slowly**" (L344-345).
5. **`L(m37) = 2` forces `J_max = 4`.** "the fourth is exact because `L(m37) = 2` forces `J_max = 4`, so the entire mass that a depth-3 dictionary cannot place - measured as `over0 = loss = 3,052` - is `n_4`, and `n_5 = 0`." (L458-460). Complete.
6. **A truncated run only emits real windows.** "Every window a truncated run emits is a genuine `(window, phase)` pair of the real machine, so its largest value is a realised gap." (L511-512). The upper side
7. **The flank envelope.** "a legal word of length `J - 2` forces its middles into the two letter classes, of sizes about `q'/3` and `2q'/3`, so past the peak each extra letter costs more span than the two flanks can return." (L552-554).
8. **What the record costs to certify.** "to certify a record of size `v` the instrument must resolve the base-side machine's opening pattern over stretches of length `v`, and the number of distinct such patterns is within a small factor of the machine's own opening count" (L498-500). Ends "The ladder buys rungs by forgetting; the record is the one thing that cannot be forgotten." (L501-502)
9. **The threshold is free.** "`F(M + q') >= F_2(M) > F(M)` with no computation (`alignment-rules.md` 3.7, 'the lower side is forced'), so `theta = F(M) + 1` is a valid lower bound" (L416-418). Complete.
11. **The slack as a race.** "A unit of record depth is worth roughly one middle gap of `M` ... while a rung of budget is worth `q' - q'_prev`, which is 4 to 6. So the budget question is, at least on these five rungs, entirely a question about **when the record's depth increases**" (L545-548). No further step.
---

## Open leads

1. **The named child**: "**the `Q*_J` peak sits at `J <= 4` at every rung, including the two rungs where `J_max = 5`.** ... If 'the peak is at `J <= 4`' could be proved for every machine, the record law's maximum would be over four depths instead of `L + 2`" (L710-719). Not picked up in this document.
2. **The functionals**: "Nothing here is claimed monotone; they are listed so the next branch can test them." (L561-562); "Those two crossings are the cleanest things here for the next branch to test for monotonicity." (L582-583; L671-673)
3. **`F(43)`** not reached (L472-473); "The next rung needs the m29 dictionary at depth 19-21" (L734-735) (section 5.1 says "depth 18", L484-485; both as written); `|D_18(m29)|` is "extrapolat[ed]", not measured (L489-490).
4. **The multi-gear form** of the same identity: "not attempt[ed]" (L597-598).
6. **The `41 -> 43` row** is partial: `W_1/N` and `Z_1/N` only, "computed on a dictionary missing `3,052` of `8.5 x 10^12` openings" (L570, L574-576).
7. **"docs/proofs/10's open rider"** (`L` bounded), "that this branch watched grow (`L_pad = 1, 2, 2` ...)" (L276, L714-716).
8. **The residual**: "node R1.2's chain statement, unchanged" (L604).
9. **`F_4(37)`** "is out of reach" (L526-527).
