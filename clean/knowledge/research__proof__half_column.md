# research/proof/half_column.md

## Objects

1. **Column** `k`: "the pair `(6k - 1, 6k + 1)`; its **members** are those two integers. Column `k` is a **twin column** if both members are prime." (L30-31)
2. **Strike / machine**: "Gear `g` (a prime `>= 5`) **strikes** column `k` iff `k = +- u_g (mod g)` with `u_g = 6^{-1} mod g = round(g/6)`. Machine `M = {5..y}`." (L31-32)
3. **Home column**: "`u_g` is the **home column** of gear `g`: `g = 6 u_g -+ 1` is a member of it" (L33-35).
4. **Letters**: "`a_g = 2 u_g` (short), `b_g = g - 2 u_g` (long); `a_g + b_g = g`" (L36).
5. **Half-column map**: "`h(v) := v/2`, read as a column index. For even `v` this is the genuine column `v/2`, whose members are `3v - 1` and `3v + 1`. For odd `v` it is a **half-column**: the 'members' `3v - 1`, `3v + 1` are both even, and the map is applied again to their odd parts." (L37-39)
6. **Leg(v), Pad(v), coupled / uncoupled**: "`Leg(v) = {g prime >= 5 : g | 3v - 1 or g | 3v + 1}` ... `Pad(v) = {g : g | v}`. `v` is **coupled in M** if `(Leg(v) u Pad(v)) n M != {}`, i.e. some gear of `M` can strike two columns at distance `v` ... otherwise `v` is **uncoupled in M**." (L40-43)
7. **Gap spectrum** `Spec(M)`: "the set of gap sizes realised between consecutive openings of `M` over a full period. `F(M) = max Spec(M)`." (L44-45)
8. **Record word at layer g**: "the gap word of `{5..g}` inside the record stretch of `M`. Its **letters** are the interior gaps the new gear must strike; the other pieces are **flanks**." (L46-48)
9. **Quarter column**: for odd `v`, "`c = (v - 1)/4` (when `v = 1 mod 4`, upper member `6c + 1`) or `c = (v + 1)/4` (when `v = 3 mod 4`, lower member `6c - 1`)" (L70-72, restated L153-155).
10. **Fibre of the half-column map over a column**: "Exactly three distances have half-column `c`: `2c`, `4c - 1` and `4c + 1`" (L165-166); "The fibre of the half-column map over a column is the alphabet of that column's gears." (L173-174)
11. **Pad / bare letter / wrapped letter** (classification of consecutive struck pairs): "pads (`delta = 0 mod g`), ... bare letters (`a_g` or `b_g`, landing on the home column) and ... wrapped letters (`a_g + k g`, landing elsewhere)" (L221-223); window version "`a_g + kg` or `b_g + kg`" (L378-379).
12. **Relative frequency** `r(v)`: "`r(v) = count(v) / median{count(w) : |w - v| <= 4, w coupled}`" (L257-258).
13. **Two kinds of hole**: "4 are uncoupled (arithmetic holes ...) and 7 are coupled (capacity holes)" (L283-284).
14. **Halving tree**: "take every piece of the record at every layer, half-column it, factor the members of that column, take those gears' home columns, and repeat" (L328-329); seed columns, closure, terminal columns (table L331-334).
15. **Window and frame**: window "`q/6 + 1 .. (q^2-1)/6`", "its longest opening-free stretch of length `V` at position `x`" (L353-354); frame "the region below the window where every column is blocked by its own member gear" (L371-372).
16. **(HC-R)**: "the number of gaps of size `v` per period of `{5..y}` is smaller by a factor `>= c(y)` when `v` is uncoupled than for coupled `w` with `|w - v| <= 4`." (L506-507)

## Laws, each with its status

1. **H1** "`h(a_g) = u_g`, and the quarter column of `b_g` is `u_g` with member `g`. **1228 of 1228** gears `5..10007`. Proved." (L461-462; argument L143-147)
2. **H2** "For even `v`, `Leg(v)` = prime factors `>= 5` of the members of column `v/2`. **1000 of 1000**. Proved." (L463-464; L149-151)
3. **H3** "For odd `v`, exactly one of `(3v -+ 1)/2` is coprime to 6 and is the member `6c -+ 1` of the quarter column `c = (v -+ 1)/4`. **1000 of 1000**. Proved." (L465-466; L153-158)
4. **H4** "Island coupling `= Pad(delta) u Leg(delta)` above 7. **1000 of 1000**." (L467; L160-163) - stated as measured, no "Proved" tag.
5. **H5** "The fibre over column `c` is `{2c, 4c-1, 4c+1}` `=` the letters of column `c`'s gears. **2000 columns / 1436 gears, 0 exceptions**. Proved." (L468-469; L165-174)
6. **H6** "For `v < y^2/3`, uncoupled in `{5..y}` iff `y`-rough with a twin half-column above `y`. **5,505 of 5,505** cells." (L470-471); full statement L292-300, range "every prime `y = 5..199` and every `v < y^2/3`: **0 exceptions**". Measured (no "Proved" tag). One-line form: "the even distances a machine cannot couple are exactly twice the twin columns above it, i.e. exactly the short letters of the twin gears the machine does not yet own." (L302-304)
7. **H7** "A column is a fixed point of the halving descent iff it is a twin column. Proved; measured at **2 of 2** record closures (terminals `{1,2,3,5}`)." (L472-473; proof L336-342)
8. **H8** "Every record letter lands on the new gear's home column. **11 of 11** rungs' letters (= arc_multiset R8 re-coordinatised, cited)." (L474-475; L209-211)
9. **H9** "Every consecutive struck pair of every record layer has `delta = 0` or `+- d_g (mod g)`. **398 of 398**, 0 illegal (= the chain law, cited, instrument check)." (L476-477; L134-135)
10. **H10** "Every uncoupled size is depleted (`r < 1`). **10 of 10** (machine, size) cells." (L478); "9 of 10 have `r < 0.2`, and 8 of 10 sit at or below the 10th percentile" (L273-274). Measured, m7..m31.
11. **H11** "Every coupled absent size lies within 6 of `F`. **7 of 7**." (L479; L284-285). Measured.
12. **H12** "The window's longest stretch is coupled in `M`. **160 of 160** rungs." (L480; L367). Measured, `q = 23..997`.
13. **H13** "No illegal chain distance anywhere in the window's longest stretches. **7,989 of 7,989** pairs (= the chain law again)." (L481-482)
14. **Instrument gate (corpus reproduced)**: "`F = 5, 7, 11, 18, 25, 34, 43, 58` at m7..m31; runner-ups 40 (m29) and 55 (m31)" and the record starts and layer words (L129-133). Exact full periods.
15. **Spectrum table** m7..m31: period, gaps, `F`, `|Spec|`, absent sizes, uncoupled sizes (L238-247), exact; "m31 lacks 54 as well as 56 and 57; the corpus records only the two nearest the top" (L249).
16. **Record chain-distance census**: "over all layers of all 14 record stretches there are 152 consecutive struck pairs -- 25 pads ..., 121 bare letters ... and **6 wrapped letters** ... **121 of 127 non-pad chain distances in a record are bare letters** ...; 0 illegal." (L221-225). (L135 gives a different total, 398 pairs, for "every pair of consecutive struck openings of every record layer"; both numbers are as written.)
17. **Flanks**: "569 of the 713 pieces over all layers are coupled in the machine below, and **36 of the 39 pieces of the 14 top-layer words** are." (L226-227)
18. **Step at zero**: median `r` by number of coupling gears, m29 "`0 -> 0.008`, `1 -> 0.776`, `2 -> 1.056`, `3 -> 0.807`, `4 -> 3.146`"; m31 "`0 -> 0.060`, `1 -> 0.739`, `2 -> 1.407`, `3 -> 1.168`, `4 -> 2.574`" (L278-281). Measured.
19. **Spectrum flip table**: counts of `v = 4, 6, 24, 36, 41` at m7..m31 (L312-318); "`v = 4` is absent at m7 and appears the moment gear 11 arrives; `v = 6` ... becomes ordinary the moment gear 17 arrives; `v = 41` is absent at m29 and appears the moment gear 31 arrives" (L320-322). "Exact full-period counts" (L441).
20. **Halving-tree closure**: m29 record closes on 6 columns `1, 2, 3, 5, 6, 11`; m31 record on 8 columns `1, 2, 3, 4, 5, 6, 9, 29`; terminal columns `1, 2, 3, 5` at both (L331-336, L344-349). Measured, 2 records.
21. **Window under the map**: "The half-column lands BELOW the window at 142 of 160 rungs" (L369); "Column `V/2` is an opening of `M` (a twin column) at 4 of 160 rungs, blocked at 156" (L375); letters "7,989 consecutive struck pairs: 1,893 pads, 4,644 bare letters ..., 1,452 wrapped letters ..., **0 illegal**. So **4,644 of 6,096 non-pad distances (76.2%) land on the closing gear's home column**, against 121 of 127 (95.3%) in the records" (L377-380). Measured, 160 rungs.
22. **F(M) is coupled**: "`F(M)` is coupled at 8 of 8 machines (`F = 34 = 2*17`, padded by 17; `F = 43`, coupled by 5 and 13; `F = 58`, coupled by 5, 7, 29)" (L415-416). Measured.
23. **Alphabet bound at a rung**: "at most `3 round(y/6) ~ y/2` distinct letters, of which only `2 pi(y) - (twin pairs below y)` are real. Exact, but it is the arc multiset counted again (arc_multiset, cited)" (L488-492).
24. **Spectrum fullness**: "`|Spec| = 4, 7, 10, 17, 23, 33, 41, 55` at m7..m31 against `F = 5, 7, 11, 18, 25, 34, 43, 58` -- the spectrum is within 3 of full at every machine" (L493-495). Measured.

## Regularities whose mechanism is open

1. **Coupled absent sizes sit at the top**: "**Every coupled absent size lies within 6 of `F`: 7 of 7**" (L284-285); the document says the map "splits the spectrum's holes into an arithmetic class it explains and a capacity class at the top that it does not" (L286-288). mechanism: open for the capacity class.
2. **Depletion of uncoupled sizes**: 10 of 10 cells `r < 1` (L273); mechanism is "described, open" (L532); "The effect is a **step at zero, not a gradient**" (L278), "Having one coupling gear is worth a factor of about 100; having four more is worth a factor of 3" (L280-281).
3. **Non-monotone coupling count**: "3 coupling gears are worse than 2" (L575; values L279-280). mechanism: open.
4. **The record's top word lives in two columns at every deep machine** (L450-453; L212-217): m23 word in columns 2 and 4 "carrying BOTH letters of column 4"; m31 word "the fibre over column 6 flanking the fibre over column 5". Stated as observation; mechanism: open for the flanks' columns.
5. **Top-layer flank failures are all the piece 6**: "the three failures at the top layer are all the same piece, `6`, at m13 (twice) and at one m17 record class ... the record's uncoupled flank is the letter of the gear about to arrive" (L228-232). mechanism: open.
6. **Window stretch halves into the frame**: "at 142 rungs, because `V < q/3` there. The 18 exceptions are exactly the rungs where the stretch is long relative to the gear: `q = 23, 29, 31, 53..73, 139..157, 439..461`" (L371-373). The stated reason is the inequality `V < q/3`; nothing is given for why the exceptions fall on those rungs.
7. **Wrapped letters in the window vs records**: "The window's stretches use wrapped letters seven times as often as the records do: a record is a word in bare letters; the window's longest stretch is not." (L380-382). mechanism: open.
8. **The persistent depletion of 24 and 36**: "the sizes are still depleted by factors 44 and 17 -- the obstruction weakens as the machine grows but does not lift" (L322-324).
9. **Uncoupled sizes are never near F except 41 at m29** (L496-498; L570 "no uncoupled size is within 2 of `F` except 41 at m29"). Stated, mechanism: open.
10. **m29's three uncoupled sizes are the three rarest relative sizes in the whole spectrum** (L274-275).

## Construction arguments

1. **Coupling at a short distance is membership of a column.** "A gear can strike two columns at distance `v < g` only if `v` is one of its own two letters, i.e. only if `h(v) = u_g`, i.e. only if the gear is a member of column `h(v)`. So **coupling at a short distance is membership of a column**, and `{5..y}` can couple at short distance `v` only if it owns a member of column `h(v)`." (L391-394). Continues into item 2.
2. **No gear can chain at a twin-column distance above `y`.** "A distance `v <= F` whose column is a twin column above `y` is a distance at which NO gear of the machine can chain: no fusion of the record type can place two of its strikes `v` apart, and a gap of that size has to be assembled from unrelated pieces." (L396-399).
4. **The halving descent is well founded and its fixed points are the twin columns.** "the home column of a prime factor `p` of `6c -+ 1` is `u_p = round(p/6)`, which equals `c` iff `p` is itself a member of column `c`, and is strictly smaller otherwise (a proper factor `p` of a member has `p <= (6c+1)/5 < 6c - 1`). Hence a column is a fixed point of the halving descent if and only if both its members are prime" (L336-342).
5. **Twin gears share a short letter because they share a column.** "a twin column contributes ONE short letter for two gears, because both gears sit in the same column" (L187-188); "`a_29 = a_31 = 10` because 29 and 31 are the two members of column 5 ... That is why both records carry the letter 10, and why the twin rung gains a gear without gaining an arc." (L218-220). No further step.
6. **Every frame column is blocked.** "every frame column is blocked by its own member" (L376), used to explain why column `V/2` is blocked at 156 of 160 rungs. Stops there ("a triviality once (b) is seen").
7. **`v = 1` cannot be coupled.** "`3 - 1 = 2` and `3 + 1 = 4` are powers of two, so `Leg(1) = Pad(1) = {}` and every machine has adjacent openings" (L90-92). Used only to exclude `v = 1` from P8.
---

## The owner's words

none quoted. (The document refers to "item 1" .. "item 5" of its brief, L139, L190, L234, L326, L351, and calls the fibre result "not asked for", L165; no instruction, idea or prediction is attributed to the human.)

## Open leads

1. Nothing later in the document picks it up.
2. **The frame pointer**: "the observation that the window's stretch halves into the FRAME at 142 of 160 rungs is a new pointer for anything relating the window's hardest object to the region that holds the gears themselves." (L541-543). Not followed in the document.
3. **Capacity holes**: the 7 coupled absent sizes within 6 of `F` are "a capacity class at the top that it [the map] does not [explain]" (L286-288).
4. **m31 lacks 54**: "m31 also lacks 54, which the corpus does not record" (L444-445; L249).
5. **Filing of survivors**: "H5 and H7 ... go beside arc_multiset R8 as the column reading of the record word; H6 and the depletion table go beside the gap-spectrum entries" (L539-541).
6. **24 and 36 not yet flipped**: "For `v = 24` and `v = 36` the columns (71,73) and (107,109) are still above m31, and the sizes are still depleted" (L322-324). The flip for these sizes is not observed inside the range.
7. **The uncoupled flank as "the letter of the gear about to arrive"** (L231-232): observed at one m17 class, not tested further.
8. **The 18 exception rungs of the frame statement** (`q = 23, 29, 31, 53..73, 139..157, 439..461`, L373): listed, not examined.
