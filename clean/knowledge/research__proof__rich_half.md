# research/proof/rich_half.md

## Objects

- a1. ENGINE ("Vocabulary (owner's, canonical)"): "the primes up to `q` in the anchored column coordinate (column `k = (6k - 1, 6k + 1)`; gear `g` strikes `k` iff `k = +-u_g mod g`, `u_g = 6^-1 mod g`)" (L16-17).
- a2. The ladder `M -> M + q'`; letters "`a = 2u mod q'` reduced to `min(d, q' - d)`, `b = q' - a`; the skip half (letters `2q'`, `a + q'`, `b + q'`)" (L18-19).
- a3. The PULLBACK `M^(q')`: "the machine with the same gears and separations `2 u_g q'^-1 mod g`, whose openings in `n` consecutive multipliers are what a word of `M + q'` along the new gear's tooth progression sees" (L19-21); exactly: "the multiplier `m` is OPEN iff the column `x_0 + s_j + m q'` is open in `M`; gear `g` forbids the two residues `m = (+-u_g - x_0 - s_j) q'^-1 mod g`" (L32-35).
- a4. Twisted arc `a'_g = min(s'_g, g - s'_g)` (L35); "`a'_g = min(+-(3 q')^{-1} mod g)`" (L232).
- a5. `Omega^full(n)`: "the most openings of the pullback of `M` in `n` consecutive multipliers (slots `0, q', 2q', ..., (n-1) q'`) over all translates `x_0 mod P(M)`" = "the largest subset `O` of the `n` slots such that every gear `g` has a phase avoiding `O`" (L38-41); the corridor value `Omega_{5,7}(n; q' mod 35)` "is the same object with gears 5 and 7 only" (L45-46).
- a6. The joint two-class value `Omega^(2)(T; q', s)` = "the largest feasible subset of the slot set `{m q' : 0 <= m <= T} u {s + m q' : 0 <= m <= T_1}`" (L47-49).
- a7. The record's windows: fusion `(f_L, w_1, ..., w_L, f_R)`; class-`j` window `W_j`, `n_j = |W_j|`; `Omega_slots` "the largest feasible subset of the slot set `W_0 u W_1`"; "The **deficit** is `Omega_slots - (L + 1)`; the **rank** of the record's translate is the fraction of the `P(M)` translates whose opening count on those slots is `>= L + 1`" (L50-60).
- a8. Collision deficit `c(g, h; L) = max_g(L) + max_h(L) - joint_max(g, h; L)` with the twisted separations (L61-62).
- a9. `min_g(n)` "the fewest of `n` consecutive multipliers gear `g` must strike", `joint_min`, and the coincidence `k(g, h; n) = min_g(n) + min_h(n) - joint_min(g, h; n) >= 0` (L63-65).
- a10. Stacking deficit `D(n) = (n - Omega^full(n)) - max_g min_g(n) >= 0`: "zero iff every gear's forced strikes can be stacked on the strikes of the most-constrained gear" (L65-67); the pair's own `D_{5,7}(n) = joint_min(5, 7; n) - max(min_5, min_7)` (L515).
- a11. `T = floor((F(M+q') - 2)/q')`; per-class cap `2 Omega^full(T+1) - 1`; joint cap `max_s Omega^(2)(T; q', s) - 1`; E3's `CC` (L276-278).
- a12. The prefix chain `Omega_{5}, Omega_{5,7}, Omega_{5,7,11}, Omega_{5..13}, ...` (L242-243).
- a13. Argmax set and admissible phases per gear (the start class) (L541-542).

## Laws, each with its status

- b1. Only the gears `g <= 2n` bite: argued in 0.1 (L41-44); measured "at 180 of 180 `(n, rung)` cells" (L238-239).
- b2. "Gears 13 and above lower nothing. The prefix chain ... is constant from gear 11 on at 180 of 180 cells. To `n = 20` the pullback's rich function is `Omega_{5,7,11}(n; q' mod 385)`." Measured (L242-244).
- b3. "Gear 11 lowers the corridor value at six rungs, never by more than 2: first at `n_0 = 11, 19, 15, 17, 20, 10` at m23, m29, m37, m41, m47, m53, and not at all to `n = 20` at m19, m31, m43." Measured (L245-247).
- b4. "The argmax patterns are gear 5's. Every richest window to `n = 20` is a union of runs of three consecutive multipliers on the three open residues mod 5 ..., thinned by 7 and 11" (L251-253). Measured.
- b5. Stacking deficit: "`D(n) = 0` for `n <= 6` at 9 of 9 rungs and first becomes positive at `n = 7` (m29, m41, m47, m53), `n = 11` (m19, m23, m31, m43) or `n = 12` (m37); by `n = 20` it is 3 at every rung. Its smallest forcing subset is the pair `{5, 7}` at 96 of 101 positive cells" (L254-258). Measured.
- b6. Per-class cap at `T = 2`: "`2 Omega_5(3) - 1`, which is **3 if `q' = +-1 (mod 5)`** ... and **5 if `q' = +-2 (mod 5)`**"; "E2's per-class form with its true modulus, 5 and not 35" (L294-300). Slack `1, 2, 0, 2, 1, 3, 3, 1, 0`, tight at m29 and m53 only (L293-294).
- b7. "The joint two-class form reproduces E3 exactly at 9 of 9 rungs, `3, 2, 3, 4, 3, 3, 3, 5, 3`, and gears `>= 11` change none of the nine values" (L301-302). Measured.
- b8. Cap tables for `T = 1..9` (L314-325): "Every form is linear in `T = F(M+q')/q'`; the pullback with all gears changes the constant, not the shape" (L329-330).
- b9. Record-translate table, 7 rungs: deficits `0, 0 | 1, 0 | 0 | 1 | 1, 1 | 2 | 0` at 13->17 .. 37->41 with ranks and exact translate counts (L342-363).
- b10. "`n_j <= 3` at every fusion" (14 of 14) (L144, L372).
- b11. "The deficit is always a struck tooth slot inside a flank, and gear 5 is among its strikers wherever the position is known to 29 -> 31" (L374-379); at 31->37 "`x_0 + 37` (the pad slot) is struck by **23 alone**" (L378). Measured.
- b12. E4 (the arc floor, any separations): "Let `g, h >= 5` be two-class gears with any separations ... `c(g, h; L) = 0` for every `3 <= L <= max(a_g, a_h)`, and `c(g, h; 2) = 0` unless exactly one of the arcs is 1." Proved in the document (L448-465), four steps; exhaustive check 0 exceptions in 2,473,871 instances with both arcs `>= 2`, 10,846 exceptions with an arc equal to 1, "all at `L = 2`" (L443-446). Not in the kernel: "belongs in the kernel" (L659-660).
- b13. On the pullbacks the floor's exception count is "`(number of arc-1 gears) x (number of other gears)` at 9 of 9 rungs"; real-teeth control 0 exceptions (L437-439).
- b14. Shared-arc law (file 21 Theorem 2): "proved for any separation; on the pullbacks it holds at every shared-arc pair (0 exceptions in 44 pairs)" (L476-477).
- b15. Shared twisted arc condition: "`3 q' a = +-1 (mod g)` and `(mod h)` together, so `gh` divides `(3 q' a)^2 - 1`" (L478-479). Twin pairs share a twisted arc at 5 of 9 rungs (L485-486).
- b16. E5 (the coincidence law): "For any two gears with any separations, `k(g, h; n + gh) = k(g, h; n) + 4`, and `joint_min(g, h; n + gh) = joint_min(g, h; n) + 2g + 2h - 4`." Proved in the document by file 21's Theorem 1 argument (L497-502); "0 violations in 47,603 instances" (L503-504).
- b17. `D_{5,7}(n)` agrees with `D(n)` at 20, 10, 18, 20, 14, 16, 20, 19, 15 of 20 lengths at m19..m53 (L518-528).
- b18. Start class: argmax fixes "a residue SET of density 1 to 2 %"; "Exception count for 'the record's start lies in the argmax classes': 3 of 7 rungs" (L551-552, L563-564).
- b19. Record occurrences per period: "13 -> 17 has 20 record stretches per period, 17 -> 19 has 20, 19 -> 23 has 4, 23 -> 29 has 2, 29 -> 31 has 4, 31 -> 37 has 2" (L355-357).
- b20. The 37->41 record slot set: "`Omega_slots = 3`, attained by exactly two subsets, `{0, 41, 55}` (the record's own openings) and `{0, 14, 55}`" (L410-412).
- b22. Instrument gates (L171-179), including "`(5, 6, 7)` at 13 -> 17 which the witness list omitted" (L174).
- b23. Twisted separation: "the twisted separation is `(3q')^{-1} mod g` because `2 u_g = 3^{-1} mod g`" (L232-233).

## Regularities whose mechanism is open

- c1. Filed under "Measurement with no structural content" (L649-651).
- c2. Gears 13..37 lower nothing at 180 of 180 cells (L242-244). A mechanism paragraph is given (L260-270) but ends "some phase does it at every cell computed";
- c3. "the two tight rungs are the two with `q' = +-1 (mod 5)` and `L = 3`" (L298).
- c4. "The record's word is the bare letter `a` alone at the three deficit rungs ... or begins with `a` ..., and contains `b` or the pad at the deficit-0 rungs ...
- c5. Gear 5 among the strikers of the struck flank slot at 4 of 4 known positions to 29->31 (L374-377, L587-588).
- c6. `D(n)` "by `n = 20` it is 3 at every rung" (L255-256).
- c7. The forcing subset is `{5, 7}` at 96 of 101 positive cells (L256-258).
- c8. Joint cap "grows like `T` (about one letter per unit of `T`, against `(6/7) x 2` per class)" (L327-328).
- c9. "the fraction of translates at the maximum is 1.6 %, 0.63 %, 1.2 %, 0.07 %, 1.1 % ... while the record occurs 1 or 2 times per period" (L403-405).
- c10. The pullback floor exceptions equal `(arc-1 gears) x (other gears)` at 9 of 9 rungs (L437-438) - explained by E4 step (iv) (L462-464); listed here because the document states the count first as a measurement.
- c11. The onset of coincidence being later than "both forced" at 1 to 11 pairs per rung (L506-508): one instance explained, "no law" (L511).

## Construction arguments

- g1. Only gears `<= 2n` bite: "A gear `g >= 2n + 1` can always be phased off `n` slots (the complement of `n` residues has `g - n >= n + 1` residues, a cyclic interval long enough to hold any arc `<= (g - 1)/2`), so **only the gears `g <= 2n` of `M` bite**, and `Omega^full(n)` depends on `n` and on `q' mod (gears <= 2n)` alone." (L41-45). Completed; checked 180 of 180.
- g2. Why the large gears are invisible: "A gear `g` in `(n, 2n]` is forced to strike at least one multiplier of the window (`min_g(n) >= 1` iff `n >= g - a'_g`), and a gear `g <= n` at least `2 floor(n/g)`; the union of the strikes of 5 and 7 at their optimum already covers `n - Omega_{5,7}(n) >= 4n/7 - 1` multipliers. A gear with one or two forced strikes has `g` phases to place them and needs only that its teeth land on the struck set; with more than half of the window struck and the teeth at an arbitrary twisted separation, some phase does it at every cell computed." (L260-266).
- g3. P4: "no gear above 5 bites a window of `<= 3` multipliers (`2n + 1 = 7`)" (L101-102); at `T = 2` "twisted arc 2: the two free residues of three consecutive multipliers are adjacent and cannot hold the teeth" (L295-296). Completed.
- g4. E4's proof, steps (i)-(iv): "(i) A run of `L <= a_h` columns has all its pairwise distances `<= L - 1 < a_h <= h - a_h`, so gear `h`'s two teeth ... cannot both lie in it: `h` strikes at most one column of the run, and it can strike any chosen column (its phase is free) ..." (L454-465). Completed (QED).
- g5. E5's proof: "a window of length `n + gh` is a window of length `n` plus one full period, which carries exactly `|U| = 2g + 2h - 4` marks of the union pattern and `2h`, `2g` marks of the single patterns, whatever the start" (L500-502). Completed (QED).
- g6. The trade-off: "A stretch of length `G` holds about `2G/q'` tooth slots. At a richest translate the word opens `Omega_slots` of them and the flanks are short ... At the other rungs the record takes a long flank that swallows a tooth slot ..., i.e. it trades one opening of the pullback for `f_L` or `f_R` columns of poor interval." (L380-386).
- g7. Twins on the pullback: "the shared arc is `3 a = g -+ 1`, destroyed by the factor `q'^{-1}`" (L638); "the head collision's content ('5 and 7 are twins') does not survive the twist" (L487-488).
- g8. Start class: "the other 26,206 classes at 19 -> 23 open the same three slots and are not records because the interval around them is not poor" (L553-555).
- g10. Onset of coincidence: "gear 7's two forced strikes (adjacent teeth, arc 1) must sit in the window's middle (`{3,4}, {4,5}, {5,6}`) while gear 13's single forced strike must sit within its arc of an end (`{0,1,2,7,8,9}`)" (L509-511). One instance; "no law".
- g11. P5's pre-registered mechanism: "the richest translate would put an opening of `M` on a tooth slot inside a flank, which shortens the stretch" (L109-110). Outcome: "the mechanism is as predicted" (L144), deficit `>= 1` at 3 of 6 rungs.
- g12. Theory T: "The record of `M + q'` is a two-coordinate object: poorest along the column ... and rich along the new gear's stride" (L78-81).

## The owner's words

- d1. "Vocabulary (owner's, canonical). ENGINE = ...; the PULLBACK ...; `Omega(n)` = the rich-interval function ..." (L16-23). Used throughout.
- d2. "From the unstick file (the owner's brief; adopted as the scorecard)" (L88): "**P1.** `Omega^full(n) < Omega_{5,7}(n)` (the corridor value) first at some `n_0(q') <= 12` at every rung m19..m53, decided by the gears 11..23 whose pullback arcs exceed `n_0/2`." (L90-91). Tested;

## Open leads

- f1. "(i) Whether gears `>= 13` ever lower `Omega^full(n)` at some `n > 20` (... the computation is `2^n` masks and is cheap to `n = 26`; a proof would be a covering statement about runs of three mod 5 and the teeth of a gear `g` with `a'_g` arbitrary)." (L655-659).
- f2. "(ii) Formalisation: E4 is four elementary steps about residues in an interval and belongs in the kernel beside file 20's Lemma 2; E5 is file 21's Theorem 1 with `max` replaced by `min`." (L659-661).
- f3. Addendum not filled: "`results/positions_37.json` does not exist. The 37 -> 41 record's translate rank stays unmeasured; positions to 31 -> 37 stand." (L665); the table cells "see 4.3" (L353) and "see section 12" (L547) point at it.
- f5. The regime `T >= 3` "reached at no corpus rung" (L311): "The gears above 5 first matter at `T = 3`" (L104-105).
- f6. "Which trade wins is decided by the machine's gaps near the teeth (the flank lengths available with the slot struck), not by the pullback" (L386-387). Not followed.
- f7. The correlation "no drop iff `a'_5 = a'_7 = 1`" (L247-249): filed as measurement, not followed.
- f8. The word reading (`a` alone at deficit rungs;
- f9. The two-class admissible-tuple function: "not searched further" (L598).
- f10. 31->37: the pad slot "struck by **23 alone**" (L378) against gear 5 elsewhere; recorded, not followed.
