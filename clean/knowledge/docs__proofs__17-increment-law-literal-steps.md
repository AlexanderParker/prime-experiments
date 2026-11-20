# docs/proofs/17-increment-law-literal-steps.md

## Objects

- Machine `mN`: "machine `mN` is `{5..N}`" (L14).
- `s_min(q')`: "`u' = round(q'/6)` and `s_min(q') := min(2u', q' - 2u') = 2u'`, the smallest positive legal letter (file 05)" (L16-17).
- Increment law: "the statement `F(M + q') - F_2(M) <= s_min(q')`" (L19).
- Literal step: "A step `M -> M + q'` is **literal** if the record of `M + q'` is carried by a run whose middles are all literal letters (no padded middle); the six literal steps are 11->13, 13->17, 17->19, 19->23, 23->29, 29->31" (L21-24).
- Padded strike: "the same tooth one lap later", "worth a full `q'`" (L21).
- `v`: "the exhibited `c - a`" of three consecutive openings `a < b < c` of the old machine (L32, L35).
- Increment width and budget width: "the increment width `W_inc = v + s_min`, strictly smaller than the budget width `F(M) + q'`" (L72).
- Case-split LP-duality certificate: "the two smallest gears' phases are held (35 cases), and in every case an exact rational dual certificate shows that no stretch of width `W_inc` is fully blocked" (L73-74).
- "tooth-counterfactual family" (L51): named, not defined here.

## Laws, each with its status

- Theorem (six instances): at each literal step three consecutive openings with `c - a = v` and every gap of the new machine `<= v + s_min(q')`: 11->13 (`s_min` 4, `v` 11, `<= 15`), 13->17 (6, 16, `<= 22`), 17->19 (6, 25, `<= 31`), 19->23 (8, 31, `<= 39`), 23->29 (10, 39, `<= 49`), 29->31 (10, 55, `<= 65`) (L31-41). "the exhibited `v` is sharp at 19, 23, 29 (`F_2(19) = 31`, `F_2(23) = 39`, `F_2(29) = 55` exactly)" (L44-45). Status: kernel `Increment.increment_law_literal_steps`, `Increment.increment_11_13` ... `increment_29_31`; realisers `Increment.f2_11`, `f2_13`, `f2_17`, `f2_19`, `f2_23`, `f2_29`; upper halves `Increment.g13_le_11`, `g17_le_18`, `g19_le_25`, `IncCert23.F_le`, `IncCert29.F_le`, `IncCert31.F_le`; sharpness `Increment.f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp`, `Increment.pair_attained`; "1,749 kernel jobs" (L91-99).
- Upper bounds used: "`F(13) <= 11 < 15`, `F(17) <= 18 < 22`, `F(19) <= 25 < 31` (`Machine13.spectrum_one`, `Machine17.spectrum_one`, `Machine19.spectrum_one`, period scans ...)"; at 19->23, 23->29, 29->31 the bound "(`39`, `49`, `65`) is a case-split LP-duality certificate at the increment width ... strictly smaller than the budget width `F(M) + q'` (`48`, `63`, `74`)" (L67-76). Status: kernel.
- Measured: "It is measured to hold at 11 of 12 testable corpus steps and out of sample at 53->59" (L49-50); "`F(59) = 161` against `F_2(53) + 20 = 179`" (L102-103); "differences `F(M+q') - F_2(M)` against `s_min`: `0, 2, 0, 3, 4, 3, 20, 1, 0` at 11->13 .. 41->43" (L103-104).
- "The quantity that decides certifiability at a step is `W_inc - F(M+q')`, negative at exactly one corpus step, the padded 31->37, where the increment width asks for something false" (L85-87).
- "The increment law at a step implies the budget inequality there exactly when `F_2(M) - F(M) <= q' - s_min(q')`, which is measured true at every computed step (`F_2 - F = 2, 2, 4, 5, 7, 6, 5, ...` against `q' - s_min = 5, 7, 9, 11, 13, 15, 19, ...`) but is not itself a theorem" (L140-143).
- "the 37->41 step certified by the LP thread at the increment width (round 29, mixed split) but not kernelised" (L104-105).

## Regularities whose mechanism is open

- The increment statement holds "at 11 of 12 testable corpus steps, failing only at 31->37 by +8; confirmed out of sample at 53->59" (L101-102). The document's reading of the exception is the padded strike ("when it is worth a full `q'`", L21); no proof at the other steps beyond the six instances.
- "`F_2(M) - F(M) <= q' - s_min(q')`, which is measured true at every computed step (`F_2 - F = 2, 2, 4, 5, 7, 6, 5, ...` against `q' - s_min = 5, 7, 9, 11, 13, 15, 19, ...`) but is not itself a theorem" (L140-143).
- "`W_inc - F(M+q')`, negative at exactly one corpus step" (L86).

## Construction arguments

- "Reading: one more aligned strike buys at most one small letter over the old two-gap maximum -- unless the strike is padded (the same tooth one lap later), when it is worth a full `q'`" (L19-21).
- Covering at the increment width: "the two smallest gears' phases are held (35 cases), and in every case an exact rational dual certificate shows that no stretch of width `W_inc` is fully blocked" (L73-74).

## The owner's words

none (the source line names "Manager round 26 (the statement)", L147; no statement is attributed to the human).

## Open leads

- "the 37->41 step certified by the LP thread at the increment width (round 29, mixed split) but not kernelised" (L104-105).
- "`F_2(M) - F(M) <= q' - s_min(q')` ... measured true at every computed step ... but is not itself a theorem" (L140-143).
- The padded reading "unless the strike is padded (the same tooth one lap later), when it is worth a full `q'`" (L20-21): no statement for padded steps is formulated or tested in this document.
- "0-6.5% with the incoming tooth pinned" (L51): the residual failures with the tooth pinned are not examined here.
- "no induction step exists" (L133).
