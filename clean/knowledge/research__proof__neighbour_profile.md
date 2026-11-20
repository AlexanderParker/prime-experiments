# research/proof/neighbour_profile.md

## Objects

- a1. "Machine `M = {5..y}`, period `P = prod_{g in M} g`, column `k` is the pair `(6k-1, 6k+1)`. Gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`" (lines 20-21).
- a2. "Gap convention (max-gap): a gap is the distance between consecutive openings, taken cyclically over the period. `F(M) = max gap`. A gap of size `s` has `s - 1` blocked columns strictly inside it" (lines 22-24).
- a3. "The profile. For a realised gap size `v`, `N(v) := max over gaps of size v of (left neighbour gap + right neighbour gap)`. The 3-run span at that maximum is `N(v) + v`" (lines 25-26).
- a4. "The threshold. `v_0(M) :=` the least `v` such that `N(w) <= F(M) + 1` for every realised `w >= v`" (lines 27-28).
- a5. "Letters. `a = 2 round(q'/6)`, `b = q' - a`, for the incoming gear `q'`" (line 29).
- a6. "Attainment terms. `Q*_J(M; q')` = the largest span of a word-legal `J`-run (file 16); `Q*_1 = F(M)`, `Q*_2 = F_2(M)`, and `F(M + q') = max_J Q*_J` (the attainment identity)" (lines 30-31).
- a7. "`F_2(M)` is the largest sum of two gaps sharing an opening; write `N(0) := F_2`" (line 147).
- a8. Counterfactual family: "same gears, teeth at `+-v_g` with `v_g` uniform in `1..(g-1)/2`" (lines 210-211).
- a9. Glue construction: for four consecutive openings `x_0 < x_1 < x_2 < x_3` with `L, v, R`, a map `sigma : M -> {left, right}` and `z` the CRT solution of `z = x_0 + 1 (mod g)` for left gears, `z = x_0 + v + 1 (mod g)` for right gears (lines 234-239).
- a10. Concatenation test versions: "Version A is the manager's shift (`v + 1`, no hole; success proves `N(v) <= F + 1`); version B is the shift `v` with the hole (success proves `N(v) <= F_2`)" (lines 262-264).
- a11. "`p_g` for the distance from `x_1` leftward and `q_g` for the distance from `x_2 = x_1 + v` rightward to `g`'s nearest strike, and `d_g = 2u_g`" (lines 313-314).
- a12. Gear-5 weight: "the number of ordered class pairs realising a gap `= s (mod 5)` is `w(s) = 3, 1, 2, 2, 1` for `s = 0, 1, 2, 3, 4`" (lines 297-299).
- a13. Literal depth-3 maximum "(letters only) ... `max(N(a)+a, N(b)+b)`" and `Delta_3 = Q*_3^literal - F_2` (lines 201-203).
- a14. L6: "`left tiling = negated right tiling gear by gear`, equal exactly on gears dividing the opening's column" (lines 70-71); "a gear's left offset set is the negation of its right offset set, equal exactly when `g | x`" (lines 311-312).
- a15. The two-colouring covering condition: "for every 3-run of `M` with middle `v >= 6` there is a two-colouring of the gears whose CRT re-phasing blocks the glued target" (lines 388-390).

## Laws, each with its status

- b1. `v_0` (cap `F+1`) = 7, 6, 8, 8, 6, 21, 8 at m11..m31 (lines 118-126). Measured, full periods.
- b2. E1: "`N(v) <= F_2(M)` for every realised gap size `v >= 6`: 0 exceptions at m11, m13, m17, m19, m23, m29, m31 -- every gap of every full period, 6,226,553,025 gaps at m31 alone. Tight once (`N(7) = 55 = F_2` at m29)" (lines 413-415; table 150-158; "Zero exceptions over seven machines and 6.4 billion gaps", line 160). Status: "Measured, not proven" (line 386).
- b3. "The glue lemma (proved here; new)": (i) "the column `z + L - 1` is an opening of `M`, for EVERY `sigma`"; (ii) if the two flank ranges at `z` are all blocked then `F_2(M) >= L + R` (lines 234-250). E2: "0 of the 426 successful glues had it blocked" (lines 416-417).
- b4. Concatenation test: version B succeeds at 426 of 446 attaining runs with `v >= 6` (95.5%), version A at 230 of 446 (52%), m13..m23 (lines 267-273); at the letters B 66 of 68, A 28 of 68 and "0 of 8 at m19 and m23" (lines 275-277). Measured, exact by CRT over all `2^k` assignments.
- b5. L6 across a gap: "`p_g + q_g = -v, -v + d_g, or -v - d_g (mod g)`, the first case exactly when the two ends use the SAME tooth" (lines 317-319). E3: "0 violations in 2,389,350 (gap, gear) pairs (m13 full, m17 full, m19 sampled at 200,000 gaps)" (lines 418-419).
- b6. E4: "`F(M + q') = max_J Q*_J(M; q')` at all seven rungs m11 -> m13 .. m31 -> m37, against the recorded `F` ladder `11, 18, 25, 34, 43, 58, 88`" (lines 420-421). Attaining terms table lines 170-178.
- b7. E5: "Each of the gear-5-rare sizes 4, 6, 9 has a strictly smaller gap count than both its neighbours at every machine that realises it: 17 of 17" (lines 422-423).
- b8. E6: "The global maximum of `N` sits at `v <= 5` at all seven machines (`v = 1, 5, 2, 2, 4, 3, 2`), and the maximum over `v >= 6` sits at `v = 7` at m17..m31" (lines 424-425); "`N(6) < N(7)` at m17, m19, m23, m29, m31" (line 303).
- b9. "`Q*_3^literal - F_2 = -3, 2, 0, 2, 4, 3, 2`, which is the recorded `Delta_3` ... at all seven machines" (lines 202-203).
- b10. `N(a) - F` = "-3, +1, -1, 0, -1, +5, -2 at m11..m31" (line 138); `max_{v >= 6} (N(v) - F) = 3, 1, 3, 3, 1, 12, 8` (line 142).
- b11. Family (measured, 180/200/200 members): `F+1` form with `v_0 <= a` at 58%, 43%, 61%; `F_2` form with threshold `<= 6` at 98%, 95%, 94% (lines 213-220).
- b13. "Proven, and used" (cited): merge law and chain law (file 05, T1-T5); attainment identity (file 08); L6 (lines 379-385).
- b14. "`F({5..37}) = 88` reproduced from m31's period alone by `max_J Q*_J(m31; 37) = Q*_4 = 88`, with the maximising word `(28, 37, 12, 11)`" (lines 356-358).
- b15. Sole strikers on the m23 run `(10, 10, 23)`: "every gear is a sole striker somewhere in the run -- 5 at eight offsets, 7 at five, 11 at four, 13 at three, 17 at two, 19 at two, 23 at one -- which is L4 on this run" (lines 283-285).

## Regularities whose mechanism is open

- c1. `N(v) <= F_2(M)` for `v >= 6`, 0 exceptions over seven machines (line 160). Partial mechanism only (glue lemma); "Measured, not proven" (line 386). reason: open for the threshold 6.
- c2. The 20 version-B glue failures: "What is true of all 20 failures: they sit at the four smallest `v` in the law's range, where the flanks are longest" (lines 292-294); "the failures are not explained by" the tested hypothesis (line 292).
- c3. "The global maximum of `N` sits at `v <= 5` at all seven" (lines 163-164); spikes at "`v = 2` at five of seven machines" (lines 162-163).
- c4. Family: "94-98% of members obey it at the same threshold 6, and no member exceeds threshold 11" (lines 227-228); "the same ~90%-structural signature L6 has on this family" (lines 229-230).
- c6. "`Delta_3 in [-3, +4]` (on record)" (line 387). Listed under "Measured, not proven".
- c7. "The depth-3 maximiser is a LETTER middle at m13, m17, m19, m23, m29 -- and at m31 it is the PADDED middle `v = 37 = q'`" (lines 185-186).
- c8. P5 held: attaining term is `Q*_3` or `Q*_4` from m19 (`J = 4, 3, 3, 4`), never `Q*_2` (line 461).
- c9. The maximum of the profile over `v >= 6` at `v = 7` (line 161): a mechanism "for the SHAPE only" is given (gear-5 weight, lines 296-305), "nothing is claimed past it" (line 307).

## Construction arguments

- g1. Glue lemma (i): "For a left gear `z + L - 1 = x_0 + L = x_1 (mod g)` and `x_1` is an opening, so `g` misses it; for a right gear `z + L - 1 = x_0 + v + L = x_2 (mod g)` and `x_2` is an opening, so `g` misses it. Every gear is one or the other, so nothing strikes `z + L - 1`" (lines 243-246). "the glue always leaves a hole, so it produces an adjacent PAIR, never a single run" (line 258).
- g2. P7 pre-registration: "The two residues differ by exactly `v + 1`, so a gear used on BOTH sides forces `g | v + 1` ... gear 5 must serve both flanks whenever both exceed five columns and `5 | v + 1` only for `v = 4, 9, 14, ...`" (lines 65-68).
- g3. Gear-5 weight: "Openings lie in classes `{0, 2, 3}` mod 5, so the number of ordered class pairs realising a gap `= s (mod 5)` is `w(s) = 3, 1, 2, 2, 1` ... That is why the maximum of the profile over `v >= 6` sits at `v = 7`: 6 is a `w1` (rare) size and 7 is the first `w2` size at or above 6" (lines 297-305).
- g4. L6 across a gap: "Since `x_1 - p_g = +-u_g` and `x_2 + q_g = +-u_g`, `p_g + q_g = -v, -v + d_g, or -v - d_g (mod g)`" (lines 315-317); "the class `0` ... is available at a gap only when `g | v`, and `g | v` is precisely the condition under which a single gear could serve both flanks of the glue" (lines 327-329).
- g5. Sole strikers: "every gear is a sole striker somewhere in the run ... so no gear is idle and no gear can be dropped" (lines 283-285). No continuation.
- g7. Why the law would matter: "at `v = a` or `v = b` the 3-run is exactly a one-letter merge, so `Q*_3 = max(N(a) + a, N(b) + b) <= F + 1 + b = F + q' + 1 - a` ... It needs `v_0 <= a`" (lines 39-41).
- g8. `F_2` cap and the chain: "It gives `Q*_3^literal <= F_2(M) + b`, and the budget `F + q' = F + a + b` then requires `F_2(M) - F(M) <= a(q')`" (lines 398-400).

## The owner's words

none attributed to the owner.

## Open leads

(Judged within this document.)
- f1. "Child branch opened by this one: the two-colouring covering condition, 426/446, residue at `v` in `{6,7,8,11}` ... whether it can be proved is untested" (lines 435-437); "The lowest-order interaction not yet proven, and the next child branch" (line 388).
- f2. The 20 version-B failures (m17 `v=6` (2); m19 `v=6` (4), `v=7` (2); m23 `v=7` (6), `v=8` (4), `v=11` (2)) are not explained (lines 270-273, 292-294).
- f3. "`N(v) <= F_2(M)` for `v >= 6`" is "Measured, not proven" (line 386).
- f4. "m29 is where the mid-range gap sizes happen to reach `F + 2`, and nothing forbids a recurrence" (lines 140-141).
- f5. "any successor of it must be stated against `F_2`, not against `F`" (line 409).
- f6. "So the profile at the letters is not the whole of `Q*_3` from m31 on" (lines 187-188) - the padded middle `v = 37` at m31.
- f7. Family: "a proof of `N(v) <= F_2` for `v >= 6` cannot be purely family-combinatorial either (2-6% of members break it), but it is close" (lines 228-229).
