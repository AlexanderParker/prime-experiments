# Lane 10 reader report (review 2026-11-14)

Files and line ranges read (list source: `research/proof/review_2026-11-14/lists/lane_10.txt`):

1. research/proof/half_column.md : lines 1-575 (whole file) - read, every line
2. research/proof/island_witness.md : lines 1-729 (whole file) - read, every line
3. research/proof/iwaniec_two_class.md : lines 1-438 (whole file) - read, every line
4. research/proof/killer_attack_plan.md : lines 1-134 (whole file) - read, every line
5. research/proof/ladder_attempts.md : lines 1-260 (whole file) - read, every line
6. research/proof/ladder_closure.md : lines 1-743 (whole file) - read, every line
7. research/proof/ladder_proof_map.md : lines 1-455 (whole file) - read, every line

**Every line in the lane 10 list was read** (3,334 lines, in the order listed, with the Read tool in consecutive chunks). Nothing in the list was left unread. Nothing outside the list was read: no other documents, no scripts, no data, none of the excluded files, no web.

Item counts in this report (items as numbered under each letter):

| document | a objects | b laws | c regularities | d owner's words | e closings | f loose ends | g construction arguments |
|---|---|---|---|---|---|---|---|
| 1 half_column | 16 | 25 | 10 | 0 | 13 | 8 | 7 |
| 2 island_witness | 18 | 25 | 12 | 5 | 16 | 8 | 12 |
| 3 iwaniec_two_class | 13 | 16 | 5 | 1 | 8 | 8 | 5 |
| 4 killer_attack_plan | 9 | 10 | 4 | 0 | 8 | 6 | 6 |
| 5 ladder_attempts | 18 | 22 | 6 | 0 | 8 | 9 | 13 |
| 6 ladder_closure | 13 | 21 | 12 | 0 | 9 | 9 | 11 |
| 7 ladder_proof_map | 24 | 35 | 19 | 1 | 23 | 13 | 19 |
| total | 111 | 154 | 68 | 7 | 85 | 61 | 73 |

Note on letter d: across the seven documents exactly one item is attributed to the owner by name (document 7, "the owner's window statement", L386-387). The other six items counted under d are words the documents attribute to "the brief" (documents 2 and 3); the documents do not say whether the brief's words are the human's. No document in this lane quotes the human verbatim.

Note on letter e: where a closing does not fit classes (i)-(v) cleanly, the entry says so and quotes the reason the document gives.

Reader rule applied: items report what is written, with source line numbers (`L` = line in the source document). No evaluation, no outside knowledge.

---

## 1. research/proof/half_column.md (lines 1-575)

Header of the document: "The half-column map (branch, prover, 2026-09-05)", parent node 2g.i.a.i (L1-3).

### a. OBJECTS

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

### b. EXACT LAWS (with stated status)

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
25. **Scorecard P1-P11** (L547-559): P1-P7, P10 HELD; P8, P9 REFUTED; P11 "HELD in part".

### c. UNEXPLAINED REGULARITIES

1. **Coupled absent sizes sit at the top**: "**Every coupled absent size lies within 6 of `F`: 7 of 7**" (L284-285); the document says the map "splits the spectrum's holes into an arithmetic class it explains and a capacity class at the top that it does not" (L286-288). No mechanism given for the capacity class.
2. **Depletion of uncoupled sizes**: 10 of 10 cells `r < 1` (L273); mechanism is "described, not proved" (L532); "The effect is a **step at zero, not a gradient**" (L278), "Having one coupling gear is worth a factor of about 100; having four more is worth a factor of 3" (L280-281).
3. **Non-monotone coupling count**: "3 coupling gears are worse than 2" (L575; values L279-280). No mechanism.
4. **The record's top word lives in two columns at every deep machine** (L450-453; L212-217): m23 word in columns 2 and 4 "carrying BOTH letters of column 4"; m31 word "the fibre over column 6 flanking the fibre over column 5". Stated as observation; no mechanism for the flanks' columns.
5. **Top-layer flank failures are all the piece 6**: "the three failures at the top layer are all the same piece, `6`, at m13 (twice) and at one m17 record class ... the record's uncoupled flank is the letter of the gear about to arrive" (L228-232). No mechanism.
6. **Window stretch halves into the frame**: "at 142 rungs, because `V < q/3` there. The 18 exceptions are exactly the rungs where the stretch is long relative to the gear: `q = 23, 29, 31, 53..73, 139..157, 439..461`" (L371-373). The stated reason is the inequality `V < q/3`; nothing is given for why the exceptions fall on those rungs.
7. **Wrapped letters in the window vs records**: "The window's stretches use wrapped letters seven times as often as the records do: a record is a word in bare letters; the window's longest stretch is not." (L380-382). No mechanism.
8. **The persistent depletion of 24 and 36**: "the sizes are still depleted by factors 44 and 17 -- the obstruction weakens as the machine grows but does not lift" (L322-324).
9. **Uncoupled sizes are never near F except 41 at m29** (L496-498; L570 "no uncoupled size is within 2 of `F` except 41 at m29"). Stated, no mechanism.
10. **m29's three uncoupled sizes are the three rarest relative sizes in the whole spectrum** (L274-275).

### d. OWNER'S WORDS

none quoted. (The document refers to "item 1" .. "item 5" of its brief, L139, L190, L234, L326, L351, and calls the fibre result "not asked for", L165; no instruction, idea or prediction is attributed to the human.)

### e. CLOSINGS

1. **D1, the spectrum rule "uncoupled iff absent"** - class (i). "Dead both ways. Refuting instances: `v = 24` at m29, uncoupled and realised 1,180 times per period; `v = 42` at m29, coupled (padded by 7) and absent." (L563-565; P8/P9 L251-255, L556-557)
2. **D2, "A gap of size `v` needs a gear coupling at distance `v`"** - class (i). "Dead: five realised uncoupled sizes (6 at m11 and m13, 24 at m29 and m31, 36 at m29 and m31). The reason is structural, not incidental: a gap's endpoints are openings, and coupling constrains strikes." (L566-568)
3. **D3, the map as a bound on the record** - class (i). "Dead: `F(M)` is coupled at 8 of 8 machines, and no uncoupled size is within 2 of `F` except 41 at m29." (L569-570); "Status of the node as a route: DEAD." (L537-538); "'`F(M)` must be a coupled distance' is true and empty, since coupling is generic." (L498-499)
4. **D4, "The half-column of a window gap stays inside the window"** - class (i). "Refuted at 142 of 160 rungs -- it lands in the frame ... Kept with the sign reversed as finding 10." (L571-572)
5. **D5, the number of coupling gears as a graded predictor** - class (i). "Dead beyond the first gear: median `r` by coupling count at m31 is 0.060, 0.739, 1.407, 1.168, 2.574" (L573-575)
6. **(HC-R), the graded lemma, not opened** - class (iv). "Proving it needs a count of merge histories weighted by whether the top gear can chain -- the same counting-of-gears object the wall's thin place 1 died on (`the_wall.md` 5d) -- so the branch does not open it. It is recorded as a FACT with its measurement, not a route." (L509-512)
7. **H6 with H5 as a route to the root** - no refuting instance and no outside name; closed by a direction statement (nearest class (iii)). "it runs the wrong way for a proof: it uses the existence of those twins to describe a weakness of the machine, where the root needs the machine's weakness to force a twin. Recorded as a FACT." (L514-518)
8. **The alphabet bound** - class (iv). "Exact, but it is the arc multiset counted again (arc_multiset, cited), now indexed by the column." (L491-492)
9. **Window coupling (a)** - class (iv). "No exceptions, but little content: with `pi(q)` gears the chance of no coupling gear is tiny." (L367-368)
10. **Window (c), column `V/2` an opening at 4 of 160** - set aside as "a triviality once (b) is seen, since every frame column is blocked by its own member" (L375-376). An internal reason, none of (i)-(v) exactly.
11. **P5 / H8 and P6 / H9 not claimed as new** - stopped under the document's stop rule (L107-109) as restatements of cited internal laws: "a one-line consequence, not a measurement" (L210-211); "a one-line consequence of P1, so cited not claimed" (L553); "instrument check on the chain law" (L554). None of (i)-(v) exactly (internal citation).
12. **P11 second half (window letters land on home columns)** - class (i). "only 4,644 of 6,096 non-pad distances (76.2%) are bare letters, against 95.3% in the records, so the second half fails the 10% bar" (L559)
13. **"The number of distinct gap sizes" as something the map bounds** - class (i). "NOT bounded: `|Spec| = 4, 7, 10, 17, 23, 33, 41, 55` ... the map explains at most 4 of the 11 missing entries." (L493-495)

### f. LOOSE ENDS

1. **(HC-R)**: "What survives as an open lemma with content is the graded form, which nothing on the tree has attempted" (L503-507); left as "a FACT with its measurement, not a route" (L512). Nothing later in the document picks it up.
2. **The frame pointer**: "the observation that the window's stretch halves into the FRAME at 142 of 160 rungs is a new pointer for anything relating the window's hardest object to the region that holds the gears themselves." (L541-543). Not followed in the document.
3. **Capacity holes**: the 7 coupled absent sizes within 6 of `F` are "a capacity class at the top that it [the map] does not [explain]" (L286-288). No follow-up.
4. **m31 lacks 54**: "m31 also lacks 54, which the corpus does not record" (L444-445; L249). No follow-up stated.
5. **Filing of survivors**: "H5 and H7 ... go beside arc_multiset R8 as the column reading of the record word; H6 and the depletion table go beside the gap-spectrum entries" (L539-541). The document does not say this was done.
6. **24 and 36 not yet flipped**: "For `v = 24` and `v = 36` the columns (71,73) and (107,109) are still above m31, and the sizes are still depleted" (L322-324). The flip for these sizes is not observed inside the range.
7. **The uncoupled flank as "the letter of the gear about to arrive"** (L231-232): observed at one m17 class, not tested further.
8. **The 18 exception rungs of the frame statement** (`q = 23, 29, 31, 53..73, 139..157, 439..461`, L373): listed, not examined.

### g. CONSTRUCTION ARGUMENTS

1. **Coupling at a short distance is membership of a column.** "A gear can strike two columns at distance `v < g` only if `v` is one of its own two letters, i.e. only if `h(v) = u_g`, i.e. only if the gear is a member of column `h(v)`. So **coupling at a short distance is membership of a column**, and `{5..y}` can couple at short distance `v` only if it owns a member of column `h(v)`." (L391-394). Continues into item 2.
2. **No gear can chain at a twin-column distance above `y`.** "A distance `v <= F` whose column is a twin column above `y` is a distance at which NO gear of the machine can chain: no fusion of the record type can place two of its strikes `v` apart, and a gap of that size has to be assembled from unrelated pieces." (L396-399). **Stops at L399-401:** "That is not an impossibility -- the endpoints of a gap are openings, not strikes, so nothing forbids the size outright -- and indeed the size is realised at big machines. It is a cost".
3. **The map cannot bound F.** "The coupling condition is about two STRIKES at distance `v`; a gap's endpoints are openings. The map therefore governs how a gap of size `v` is CHEAP to build, not whether it can exist -- so it grades the spectrum and cannot bound `F`." (L413-415). Restated as the stop: "For the map to bound the record one would have to prove *a gap of size `v` requires a gear that couples at distance `v`* -- and that is measured FALSE" (L501-503).
4. **The halving descent is well founded and its fixed points are the twin columns.** "the home column of a prime factor `p` of `6c -+ 1` is `u_p = round(p/6)`, which equals `c` iff `p` is itself a member of column `c`, and is strictly smaller otherwise (a proper factor `p` of a member has `p <= (6c+1)/5 < 6c - 1`). Hence a column is a fixed point of the halving descent if and only if both its members are prime" (L336-342). The argument reaches its conclusion (H7); the line toward the root stops at L514-518 ("it runs the wrong way for a proof").
5. **Twin gears share a short letter because they share a column.** "a twin column contributes ONE short letter for two gears, because both gears sit in the same column" (L187-188); "`a_29 = a_31 = 10` because 29 and 31 are the two members of column 5 ... That is why both records carry the letter 10, and why the twin rung gains a gear without gaining an arc." (L218-220). No further step.
6. **Every frame column is blocked.** "every frame column is blocked by its own member" (L376), used to explain why column `V/2` is blocked at 156 of 160 rungs. Stops there ("a triviality once (b) is seen").
7. **`v = 1` cannot be coupled.** "`3 - 1 = 2` and `3 + 1 = 4` are powers of two, so `Leg(1) = Pad(1) = {}` and every machine has adjacent openings" (L90-92). Used only to exclude `v = 1` from P8.

---

## 2. research/proof/island_witness.md (lines 1-729)

Header of the document: "Branch R2.a.i.a.1 - THE ISLAND WITNESS UNDER PRESSURE", parent node R2.a.i.a (L1-3).

### a. OBJECTS

1. **The object for a prime (the parent's N-R4)**: "Fix a prime `q >= 5`; the machine is `M = {5..q}` (all primes up to `q`). `k_0 = (q^2 - 1)/6` is the column of `q^2`; the column at **offset** `i` is `k_0 + i` and carries the two members `q^2 + 6i - 2` and `q^2 + 6i`." (L25-27)
2. **Strike at an offset**: "Gear `g` **strikes** offset `i` iff `q^2 = 2 - 6i (mod g)` or `q^2 = -6i (mod g)`, equivalently `i = (2 - q^2) u_g` or `i = -q^2 u_g (mod g)` with `u_g = 6^{-1} (mod g)`." (L27-34)
3. **Opening**: "An offset struck by no gear of the machine is an **opening**." (L34-35)
4. **Arc `d`**: "`d = 2 u_q (mod q)` is the distance from the `q^2` column to the top gear's next tooth (`(q+1)/3` if `q = 5 mod 6` - the **short arc**; `(2q+1)/3` if `q = 1 mod 6` - the **long arc**)." (L35-37)
5. **Island for bound `B`**: "an offset that no gear `5 <= g <= B` can strike at any `q` at all (the quadratic-residue bar): for `B = 7` exactly `i = 5, 10, 12, 17 (mod 35)`; for `B = 11` twelve classes mod 385; for `B = 13` forty-eight classes mod 5,005." (L37-40)
6. **The witness**: "**The witness holds at `q`** iff some island for bound `B` in `[1, d)` is an opening; it **fails** iff every island in `[1, d)` is struck." (L40-41)
7. **The all-integers version**: "Let `q >= 5` be any integer with `gcd(q, 6) = 1` (prime or not) ... The machine is still `M = {5..q}` = the primes up to `q`, and gear `g` strikes offset `i` by the same congruence ... the only thing lost is that `q` itself need not be a gear and that `q^2 (mod g)` may be `0` for a gear `g | q`." (L43-49)
8. **Divisor classes of a gear dividing `q`**: "`i = 0 (mod g)` [the upper member `q^2 + 6i` is 0 mod g]; `i = 2 u_g (mod g)` [the lower member `q^2 + 6i - 2` is 0 mod g]" (L209-215). **Barred classes** `Bar(g)`: classes "the gear could never reach at a `q` coprime to it" (L217-218); "`Bar(5) = {0, 2} (mod 5)`" (L230).
9. **Minimum cover at a failure**: "The exact minimum number of gears needed to cover every island in `[1, d)`" (L94-95), exact ILP (L294).
10. **MBS, the blocking set of the struck islands**: "Minimum number of gears of `(7, q]` accounting for every island of `[1, d)` that is struck (exact ILP, proved optimal)" (L356-357).
11. **`K(d)`, the adversarial cover number**: "Give every gear `g > 7` its full freedom - any nonzero quadratic residue `r` for `q^2 (mod g)` ... putting its two strike classes at `(2 - r) u_g` and `-r u_g`, two classes mod `g` at the fixed separation `d_g = 2 u_g`; each gear may be used at one phase. `K(d)` is the fewest gears that can then strike **every** island of `[1, d)`." (L375-379)
12. **Counting lower bound**: "how many gears does it take for the strike budget to reach the island count" (L399-401).
13. **Sole striker**: "the gear whose removal would free an island" (L131-132).
14. **Free islands (slack)**: "Free `B = 7` islands in `[1, d)`" by band, with the band minimum as "the quantity of interest" (L126-128, L432).
15. **`S_B` and `Fail_B`**: island sets with "`S_13 ⊆ S_11 ⊆ S_7`" and failure sets "`Fail_7 ⊆ Fail_11 ⊆ Fail_13`" (L140-142).
16. **First free island and `L`**: "a free island is an opening and `L` is the first opening" (L556).
17. **Smallest possible modulus of a failure**: "the product of the `K(d)` smallest gears above 7" (L410-411).
18. **Surrogate for `q` even or `3 | q`**: "keep the machine `{5..q}` and start at the column of `q'^2` for the largest `q' <= q` coprime to 6" (L288-289).

### b. EXACT LAWS (with stated status)

1. **The divisor rule by `g mod 8`**: number of the two divisor classes that are barred classes is 0, 1, 2, 1 for `g = 1, 3, 5, 7 (mod 8)`; "**301 gears, 0 exceptions**" (L222-228), gears 5..2000 exhaustive (L202). Classical input named: "Gauss's second supplement" (L219-220).
2. **N-I1 (the multiple-of-five law)**: "If `5 | q` then gear 5 strikes **every** island class, so no `B = 7` island of `[1, d)` is ever free and the witness fails - at every size, with no exception. Measured: **13,333 of 13,333** multiples of 5 coprime to 6 up to 200,000 fail." (L233-235). Argued from the divisor rule; "Section 2 proves the 'only if'" (L568).
3. **Multiples of 7**: "**9 failures, the largest `q = 2849`, in 7,619 values.**" (L240). Measured.
4. **Witness over all integers coprime to 6** (table L244-249): 66,666 integers, 13,364 failures; coprime to 35: 45,714 integers, 22 failures, largest 1,649. The 22 failures listed (L253-255). "Above `q = 1649` there is not a single failure coprime to 35 in 45,338 integers; above `q = 2849` not one coprime to 30 in 52,574." (L259-260). Measured, `q <= 200000`.
5. **Primes vs composites by band** (L264-270): e.g. 100-1,000 primes 9 fail (0.0629), composites 7 (0.0722); 1,000-5,000 2 (0.0040) vs 2 (0.0035); 0 failures in both classes above 5,000. Measured.
6. **Prime powers**: "of 110 prime powers coprime to 6 below 200,000, exactly **8 fail** - `25, 125, 625, 3125, 15625, 78125` ... and the two small generic cases `49` and `121`." (L272-274)
7. **No object for `q` even or `3 | q`**: "`k_0 = (q^2 - 1)/6` is an integer iff `gcd(q, 6) = 1`, and `6^{-1} (mod q)` (hence `d`) exists iff `gcd(q, 6) = 1`." (L285-287). By argument.
8. **The failures table** (L296-318): for each of the 21 failing `q` coprime to 35 (17 prime), arc, `d`, islands `m`, exact minimum cover (ILP, HiGHS, proved optimal); minima up to 24 (`q = 1487`) and 25 (`q = 1649`).
9. **Short arc**: "**16 of the 17 prime failures are `q = 5 (mod 6)`** and the one exception is `q = 73`" (L320-321).
10. **Fragility**: "At 20 of the 21 failures some island has exactly one striker ... The one exception is `q = 29`, whose single island `i = 5` is struck by both 11 and 13." (L330-333)
11. **No residue coincidence**: "Over the 17 prime failures the largest class is 3 of 17 at `q mod 11`, `q mod 13`, `q mod 17`, `q mod 19`, and 2 of 17 from `q mod 23` on." (L335-336); island count at a failure "never exceeds 57 (64 including composites)" (L337-338).
12. **MBS of struck islands** (table L359-366): e.g. `q = 19699`: 1,501 islands, 65 free, 1,436 struck, MBS 220, ratio 0.153. Exact ILP on 146 machines (L199). "The MBS grows without bound - roughly `0.17 x` the island count" (L368).
13. **`K(d)`** (table L389-397): "`K(d)` is exact 3, 4, 6, 9, 14, 20 at `d = 35..1120`" and "21 .. 31" (ILP bounds) at 2,240; counting lower bound 2, 4, 5, 7, 9, 10, 11. Exact, "certified optimal by HiGHS" (L387).
14. **Failure modulus table** (L413-420): smallest possible modulus 2,431; 46,189; 3.08e7; 1.45e12; 5.59e20; 1.13e32 at `d = 35..1120`.
15. **Slack by band** (L434-441): min free `2, 4, 12, 21, 57, 107` over six bands to 200,000; "The minimum is strictly increasing over every band" (L443). Measured, primes only.
16. **Gear strike shares** (L450-461), every prime `q <= 12000`: gears 5, 7 make 0 island strikes; gear 11 share 0.0721 and sole-strike share 0.0710; "**53.7% of all sole strikes are made by gears above 100 and 22.8% by gears above 1,000**" (L466-467); "The largest gear ever a sole striker in the sweep is 11,909." (L469-470). Measured.
17. **Enrichment on higher-`B` islands** (L474-479): 0.3231 against base 0.2727 (ratio 1.185); 0.1132 against 0.0839 (ratio 1.349), over 9,605,439 free islands; "0.97 and 0.93 of the independent-gear prediction" (L485-486). Measured.
18. **Bounds 7, 11, 13** (L491-495): failures 17 / 73 / 237, largest failure 1,487 / 9,281 / 33,623 (primes `<= 200000`); five `B = 13` failures above 20,000.
19. **Nesting**: "`Fail_7 inside Fail_11 inside Fail_13` 0 exceptions in 17,982 primes" (L508); "forced by set inclusion in one line and is recorded as a gate, not a finding" (L512-513).
20. **N-I2 (the one-class witness)**: "For every prime `q` in `(13001, 200000]` **each** of the four island classes separately carries a free island in `[1, d)`: 0 exceptions in 16,436 primes. For the single class `i = 12 (mod 35)` the threshold is `q = 5477`, with 0 exceptions in 17,261 primes." (L529-533; per-class thresholds 7,109 / 11,717 / 5,477 / 13,001, L522-527). Measured. "Two classes together ... are exception-free from `q = 3467`" (L535-536).
21. **N-I3 (the short-arc witness)**: "For every prime `q` in `(20000, 200000]` a free island sits inside `[1, 0.152 d)`: 0 exceptions in 15,722 primes; and the first free island's absolute offset never exceeds **2,392** anywhere in the sweep, against an arc `d` reaching 133,331." (L550-554). Measured.
22. **N-R4 extended / N-I5**: "a free `B = 7` island exists ... every prime in `(1487, 200000]`, 17,748 primes" 0 exceptions (L624; L668-672). Measured.
23. **Table of ten exception-free statements with ranges** (L620-631).
24. **N-I4**: `K(d)` values "certified optimal, against a counting requirement of `2, 4, 5, 7, 9, 10`. The counting requirement is bounded ...; the cover number is not." (L659-667)
25. **Scorecard W1-W17** (L166-184): W1-W4, W6, W7, W9, W10, W12-W15 CONFIRMED; W5, W8 REFUTED; W11 "CONFIRMED as stated but qualified"; W16 "CONFIRMED with a correction".

### c. UNEXPLAINED REGULARITIES

1. **The witness itself (N-R4 extended)**: 0 exceptions in 17,748 primes in `(1487, 200000]` (L624). The structural reason offered is the `K(d)` modulus (L422-426), but "`K(d)` is measured at six arcs and its growth law is not proved" (L701-702).
2. **`K(d)` outgrowing the counting bound**: "it is double the counting bound by `d = 1120` and the gap widens at every step" (L403-404). Reason in words (fixed separation, L613-614); growth law "not proved" (L702).
3. **N-I2, each island class alone suffices**, 0 exceptions above 13,001 (L529-533). No mechanism given; class 12 has the lowest threshold (5,477) with no reason given.
4. **N-I3, free island in the first 0.152 of the arc and absolute offset at most 2,392** (L550-554). No mechanism given.
5. **Minimum free-island count strictly increasing by band** (2, 4, 12, 21, 57, 107; L443, L631). The free fraction is stopped as "a rate" (L444-446); no mechanism for the minimum.
6. **Composites coprime to 30 fail at the primes' rate and "stop failing at the same place"** (L280-281; L264-270).
7. **The shortfall from independence**: measured 0.97 and 0.93 "of the independent-gear prediction, the same slight shortfall the parent found at the landing. Order one, no residue left over." (L485-487). No mechanism for the shortfall.
8. **Thresholds by `B`**: "1,487 / 9,281 / 33,623 - each about `4-6x` the last, while the island density falls by `3-4x` each step" (L499-501).
9. **Fragility of failures**: a single striker on some island at 20 of 21 failures (L330-333).
10. **Sole strikes are spread over large gears**: "The last island standing is normally the private business of one large gear; it is just never the *same* large gear." (L468-469)
11. **Gear shares above the rate column**: island-strike share 0.0721 for gear 11 against `(2/g)/sum(2/g)` 0.0545, and likewise for 13..29 (L456-461). Table only; no comment in the text.
12. **MBS/struck falls** 0.556, 0.349, 0.277, 0.174, 0.176, 0.153 (L361-366), summarised "roughly `0.17 x` the island count" (L368). No mechanism.

### d. OWNER'S WORDS

The document quotes "the brief"; it does not say whether the brief's words are the human's. Items as written:

1. Brief's question, "is primality irrelevant" (L67). Followed through: all-integers sweep to 200,000. Result: "The witness is *not* a statement about the two quadratics alone: it is **false for every `q` divisible by 5** ... It *is* a statement about `q^2 + 6i - 2` and `q^2 + 6i` **plus the single hypothesis `gcd(q, 5) = 1`**" (L276-281); "it settles the brief's question" (L688).
2. Brief's prediction: "The brief pre-registers 'all 17 have `d` in the short arc (`2 u_q < q/2`)'" (L89-90). Tested. Result: "16 of the 17 ... The brief's 'all 17' is refuted." (L320-321; scorecard L171).
3. Brief's nesting direction: "a `q` failing at `B = 13` fails at `B = 11` and 7" (L143; L511). Tested. Result: "fails at **224** primes for `B = 7` and **164** for `B = 11`" (L511-512); listed in dead ends (L720-721).
4. Brief's phrasing "large gears by position" (L133, L465). Tested. Result: "there is no 'large gears by position' effect at the level of a single gear. But the aggregate says the opposite of what the brief's phrasing suggests: **53.7% of all sole strikes are made by gears above 100**" (L464-467).
5. The brief's seven items (all integers; the 17 failures; the minimum blocking set; the slack law; `B = 11` and `B = 13`; toward the root; "Report everything that holds for every `q` in the sweep without exception, with counts", L65-162). All seven have a results section (sections 2-8).

### e. CLOSINGS

1. **"The witness as a statement about the two quadratics with no hypothesis on `q`"** - class (i), with an argument. "False, with an infinite family of counterexamples: every `q = 0 (mod 5)` coprime to 6, 13,333 of 13,333 in the sweep." (L711-713)
2. **"The failures are a few small gears covering many islands"** - class (i). "Refuted: the exact minimum cover at the failures is 24 and 25 gears at `q = 1487, 1649` ... The failures are short arcs, not efficient covers." (L714-717)
3. **"The failures share a residue"** - class (i). "Refuted: over the 17 primes the largest class is 3 of 17 at `q mod 11, 13, 17, 19`, and 2 of 17 from 23 on." (L718-719)
4. **The brief's nesting direction** - class (ii) and (i). "False by set inclusion and refuted at 224 primes; the true direction is a one-line gate, not a finding." (L720-721)
5. **`B = 11` or `B = 13` as the witness frame** - class (i). "Confirmed dead at a larger scale than the parent had: the thresholds are 9,281 and 33,623 against 1,487, and `B = 13` still fails five times above the parent's sweep. Sparsity is bought at a threshold that rises faster than the density falls." (L722-725)
6. **The minimum blocking set inside the machine as a growing quantity** - class (ii). "It does not exist at all above `q = 1487` (a free island is uncoverable by the machine)." (L726-729; L349-352)
7. **W5 (cover `<= 6`)** - class (i). "refuted at 10 of the 21: the covers run to 24 and 25 gears" (L328).
8. **W8 (adversarial blocking set bounded, 8..16)** - class (i). "`K(d)` is exact 3, 4, 6, 9, 14, 20 at `d = 35..1120` and at least 21 at 2,240 - unbounded" (L175; L399-405).
9. **The free fraction** - class (iv). "that is `prod_{7 < g <= q}(1 - 2/g)` with the singular-series correction, a rate, stopped." (L444-446; "a rate, stopped" L677)
10. **Smallest striker shares** - class (iv). "i.e. `2/g` thinned by the gears below, the parent's N-R5 rate seen on a tiny sample." (L342-343)
11. **Enrichment of free islands on higher-`B` islands** - class (iv). "Order one, no residue left over." (L486-487); "Filed, not claimed" (L673-676).
12. **Counting through islands** - class (ii), cited from the parent. "large gears strike islands at exactly `2/g`, so strikes/islands is `sum 2/g` at every `B` and no counting argument through islands can force a free island." (L608-610); "The parent proved the island frame scale-free for counting" (L696-697).
13. **W7 and the nesting recorded as gates, not findings** - internal restatement. "That is N-R4 restated; it is recorded as the gate it is" (L351-352); nesting "a gate, not a finding" (L513).
14. **The stop rule itself** - class (iii) by rule. "If a sub-question reduces to quadratic reciprocity or to a Mertens/Merten-type sum it is named in one line as classical and stopped." (L60-61). Used at L219-220 ("Gauss's second supplement, named once as the classical input") and L649 ("Prior art in one line").
15. **No version of the object for even `q` or `3 | q`** - class (ii). "there is no version of the object for even `q` in which one half survives" (L287-288).
16. **Toward the root** - stated outcome, no class: "Toward the root: no length bound." (L706)

### f. LOOSE ENDS

1. **`K(d)` growth law**: "It does not yet bound anything: `K(d)` is measured at six arcs and its growth law is not proved." (L701-702); "it is where a proof would have to live" (L615-616); "the shape a proof would have to take" (L704). Not picked up in the document.
2. **`K(2240)`** is only bracketed: "21 .. 31", "ILP bounds" (L397).
3. **The smallest statement** (L583-585), "a much smaller and much better conditioned target for the interaction that R2.a.i and R2.a.i.a both stop at" (L706-707). Unproved; no next step named.
4. **N-I2 and N-I3**: "Both are measured with 0 exceptions above their thresholds." (L575). No proof attempt.
5. **Sufficiency of `gcd(q, 5) = 1`**: "necessary and (measured) sufficient above 2,849" (L713).
6. **Filed, not claimed**: "the four composite failures `121, 247, 341, 1649`; the fragility of the failures ...; the enrichment ...; the nesting ...; the free fraction" (L673-677).
7. **Sole strikes by large gears** (53.7% above 100; L466-470): stated, not followed.
8. **The independence shortfall** 0.97 / 0.93 (L485-486): stated, not followed.

### g. CONSTRUCTION ARGUMENTS

1. **A gear dividing `q` relocates its strikes onto its own barred classes.** "If a gear `g` divides `q` then `q^2 = 0 (mod g)`, so `g`'s two targets are `x = 0` and `x = -2`; both make a member `= 0 (mod g)`, and `0` is not a nonzero quadratic residue, so **a gear dividing `q` strikes exactly two of its own barred classes**" (L67-70); corrected in 2.1 to "exactly when the corresponding character says so" (L217-220). For gear 5 it runs to completion: "when `5 | q` gear 5 strikes precisely `Bar(5) = {0, 2} (mod 5)`. The four `B = 7` islands `5, 10, 12, 17` are `0, 0, 2, 2 (mod 5)`" so the witness fails (L228-235). For gear 7 it stops at L237-240: "only one of its divisor classes is barred ... not systematically". Summary L593-599 ("why the condition cannot be dropped").
2. **The object cannot exist for `q` even or `3 | q`.** "`6 | q^2 - 1` iff `gcd(q, 6) = 1`, so `q^2` is not adjacent to a column at all and `6^{-1} (mod q)` does not exist." (L51-53; L285-288). Complete.
3. **The nesting is forced.** "`S_13 ⊆ S_11 ⊆ S_7` (an island for a larger bound is barred by strictly more gears), so `[1, d)` contains **fewer** islands at larger `B` and failure is **easier**" (L140-142; L503-505). Complete; "a gate".
4. **No blocking set inside the machine.** "a free island is by definition struck by no gear of `(7, q]`. So the minimum blocking set of all the islands of `[1, d)` inside the machine does not exist" (L349-351). Complete given the measured free island.
5. **What the adversary can play is finite.** "A covered set of size `>= 3` needs two islands in one class mod `g`, so `g < d`; a covered set of size 2 taken from the two different classes needs `g | 3(i - j) - 1` for two islands of `[1, d)`, so `g <= 3d`; a covered set of size 1 is available for every island at infinitely many gears above `3d`." (L381-387). Complete as a certificate for the ILP.
6. **A failure pins `q` modulo the product of `K(d)` gears.** "A failure at `q` needs at least `K(d)` distinct gears each in one of at most four prescribed classes, so it **pins `q` modulo the product of those gears**" (L409-411); "from `d = 280` on the modulus exceeds `q` by nine orders of magnitude and more, so a failure is not a residue class that `q` can fall into - it is a single coincidence per astronomically long period." (L423-425). **Stops at L701-702:** "It does not yet bound anything: `K(d)` is measured at six arcs and its growth law is not proved."
7. **The fixed separation cannot be tuned.** "To strike **every** island the adversary must solve a covering problem, and its cost `K(d)` grows ... because the two classes a gear may place are at a *fixed* separation `d_g = 2 x 6^{-1}` and cannot be tuned to the island pattern." (L611-614). Stops at the same line, L701-702.
8. **Why the failures die out.** "as `d` grows the number of islands grows linearly while the number of gears able to take two or more of them does not." (L605-606). No further step.
9. **The short arc carries half the islands.** "`q = 5 (mod 6)` gives `d = (q+1)/3`, half the arc of `q = 1 (mod 6)`, so a short-arc machine carries half as many islands to defend." (L321-323)
10. **The counting wall.** "large gears strike islands at exactly `2/g`, so strikes/islands is `sum 2/g` at every `B` and no counting argument through islands can force a free island." (L608-610)
11. **A large gear covers at most 2 offsets of the arc.** "each large gear covering at most 2 offsets of `[1, d)` - is at least `ceil(free/2)`" extra gears to defeat the witness (L118-120). Stated in the prediction; ends with the measured minimum free count (L176).
12. **`L` is at most the first free island.** "Since a free island is an opening and `L` is the first opening, `L <=` the first free island always; that is the gate the parent recorded" (L556-557).

---

## 3. research/proof/iwaniec_two_class.md (lines 1-438)

Header of the document: "Iwaniec's Jacobsthal bound, made explicit, and carried to two classes", "PROVER D, branch 3a of `research/proof/theory_tree.md`" (L1-3). The document marks each statement `[READ]`, `[SECONDARY]`, `[COMPUTED]` or `[MINE]` (L24-26); those tags are reproduced below as its stated status.

### a. OBJECTS

1. **`A`, `Q`, `S(A, Q)`, `rho_d`**: "`A` = a set of `X` consecutive integers. `Q = q_1 ... q_r` a product of `r` arbitrary distinct primes. `S(A, Q) = #{a in A : (a, Q) = 1}`. For `d | Q`, `|A_d| = #{a in A : d | a} = X/d + rho_d` with `|rho_d| < 1`" (L52-54).
2. **`C(r)` and `C_0(r)`**: the interval length in "every interval of length `c (r log r)^2` contains at least `r` integers coprime to `q_1 ... q_r`", "`C(r) << r^2 log^2 r`" (L57-59); "For the first `r` primes, `C_0(r)`" (L68-69).
3. **The shifted-sieve setting**: "`P` another squarefree number with the same number of prime factors, `g` multiplicative ..., and `l` a multiplicative bijection from the divisors of `P` to those of `Q` (prime to prime). Hypothesis (2): `g(n) <= f(l(n))`" (L75-78).
4. **Sieve weights**: "`(lambda_n)_{n | P}`, real, with `lambda_1 = 1`, satisfying either `(+) sum_{n | m} lambda_n >= 0` for all `m | P`, or `(-) sum_{n | m} lambda_n <= 0` for all `m | P, m > 1`." (L80-81)
5. **Rosser lower-bound weights of level `y`**: "`lambda_n = mu(n)` if `n = p_1 ... p_u`, `p_1 > ... > p_u`, with `p_1 ... p_{2l-1} p_{2l}^3 < y` for every `2l <= u`; `lambda_n = 0` otherwise." (L123-125); `s = log y / log z` (L130).
6. **`X0_1(z)`, the finite one-class certificate**: "`S >= X M - R`, `M = sum lambda_n/n`, `R = sum |lambda_n| = #support`, so `j(P(z)) <= floor(R/M) + 1 =: X0_1(z)`" (L201-203).
7. **The two-class sieve in column units**: "Columns `k in Z`; gear `g` (prime, `5 <= g <= y`) strikes `k` iff `k = +-u_g (mod g)`. This is a sieve on the integers `k` removing `omega(g) = 2` classes per prime `g >= 5` ... `|A_d| = 2^{omega(d)} X/d + rho_d`, `|rho_d| < 2^{omega(d)}`." (L257-260)
8. **The window statement**: "'`F(y) < y^2/6`' is 'every run of `(y^2 - y)/6` columns has an open one'" (L260-261).
9. **`C_2`**: the constant in "`F(y) <= C_2 y^2` with `C_2 < 1/6` (the kernel route `BlockedSlots.twins_infinite_iff_survivor_in_window`)" (L4-5).
10. **Dimension and `f_2`, `beta_2`**: "a sieve with density `omega(p)/p = 2/p` ...: **dimension `kappa = 2`**"; "`f_2(s) = 0` for `s <= beta_2 = 4.2664...`" (L277-280).
11. **`X0_2(z)`, the finite two-class certificate**: "every run of `X0_2(z)` consecutive columns contains a column open under ANY two-class assignment to the primes in `[5, z)`" (L302-303); Rosser truncation parameter `beta` (L300-301).
12. **`h_2`**: "the maximum over all two-class assignments, `h_2`" (L367-368); "`A288815(n) = h_2(n)` (Ziller-Morack / Resta), `A072753 = (h_2 - 6)/6` in column units" (L384).
13. **Window budget**: "`(z^2 - z)/6`" (L328-329).

### b. EXACT LAWS (with stated status)

1. **Iwaniec 1978 theorem** `[READ]`: "There is an absolute constant `c > 0` such that for arbitrary primes `q_1 < ... < q_r`, `r > 1`, every interval of length `c (r log r)^2` contains at least `r` integers coprime to `q_1 ... q_r`." (L57-59)
2. **Lemma 1 (shifted sieve, lower half)** `[READ]`+`[MINE]`: inequality at L85-86, proof steps (i)-(iv) written out (L91-113).
3. **Lemma 2, estimates (5) and (6)** `[READ]` (L129-132); **Iwaniec 1971 Theorem 1 (1.2), Corollary (1.4), Theorem 2** `[READ]` (L137-147): "**`c_0` and `c_1` are 'absolute constants' and are not given numerically anywhere in the paper's statement; `MM(s)` itself carries an `O`.**" (L146-147)
4. **Check of (5)** `[COMPUTED]`: Rosser support count at `y = 4 z^2` is "`1.19, 1.11, 1.13, 1.15, 1.14` times `y/log^2 y` at `z = 50, 100, 200, 300, 400`" (L151-153). **Check of (6)**: exact sum is "`1.74 .. 1.97` times" the main term at `s = 2.23..2.35` (L155-157).
5. **The assembly and the constant**: "**The constant of Iwaniec's theorem is `c = e^gamma C`, with `C = exp((c_1'/2 + c_2/4 + 1) e^{-gamma})`**" (L180-182). `[READ]` assembly with constants tracked (L159-178).
6. **Loss table, one class** (L184-190): shifted sieve "none"; sieve lower function at `s = 2 + delta` "THE binding term"; remainder; `|rho_d| < 1` exact; sieve -> covering "none".
7. **Finite one-class certificate** `[COMPUTED]` (table L205-218): "`j(P(z)) <= 0.19..0.67 p^2` on `p <= 941`" (L424); weights "verified to satisfy `(-)` on all 32,767 proper divisors of `P(50)`" (L199-200); "It is 6-19x above the true `h(k)` and the ratio grows." (L222-223). Stated "Rigorous, explicit" (L220).
8. **Lemma 1 transfers verbatim to two classes** `[MINE]`: inequality L270; "checked line by line against 2.2" (L273).
9. **Lemma 2 does not transfer** `[SECONDARY]`: "`f_2(s) = 0` for `s <= beta_2 = 4.2664...` (Diamond-Halberstam-Richert; the value `[SECONDARY]` via Kao 2016)" (L279-281).
10. **The transfer's output** `[MINE]`: "`F(y) <= h_2-type bound <= C(eps) y^{beta_2 + eps} = C(eps) y^{4.2664 + eps}`" constant not explicit (L289); "It is a corollary, not a result." (L293)
11. **Finite two-class certificate** `[COMPUTED]` (table L305-322), `z = 8..72`: "each row is a theorem" (L301-302); `X0_2/((z^2-z)/6)` from 1.7 to 34.6; "Least-squares exponent of `X0_2` in `z` over `z in [24, 72]`: **3.68** (end-to-end 24 -> 72: 3.49)" (L324).
12. **The class-count implication** `[MINE]`: "If any of them gave `h_2(pi(y)) <= 6 C_2 y^2` with `C_2 < 1/6` for all large `y`, then (the real teeth being one assignment) `F(y) < (y^2 - y)/6`, and the kernel route (`twins_infinite_iff_survivor_in_window`; in print, Ziller-Morack 2017 Theorem 4.1) gives infinitely many twin primes." (L368-371); "the implication above is what is proved" (L374-375).
13. **`h_2` against the window** `[READ]`+`[COMPUTED]` (table L387-397): "The maximum over assignments sits at 0.48-0.60 of the window budget from `p = 29` on, after the `p = 13` near-miss (0.923; ZM's Conjecture 6 `h_2 < p^2 - p` holds at all 21 values, tightest there)." (L399-400)
14. **The real machine**: "`F(y)/((y^2-y)/6) = 0.382, 0.423, 0.397, 0.439, 0.403, 0.318, 0.374, 0.396, 0.333, 0.342, 0.327, 0.316, 0.282` at `y = 11..59` (`F = 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161`, max-gap units)" (L401-403). Measured.
15. **Counterfactual family**: "maxima are 1.6-1.9x the real `F` (alignment-rules 5.4), i.e. up to ~0.75 of the budget" (L403-404). Cited.
16. **Scores**: "P1 CONFIRMED, P2 CONFIRMED, P3 CONFIRMED, P4 CONFIRMED." (L411; L332-337)

### c. UNEXPLAINED REGULARITIES

1. **The real machine sits under the window budget**: `F(y)/((y^2-y)/6)` between 0.282 and 0.439 at all 13 values `y = 11..59` (L401-402). No mechanism given in this document.
2. **`h_2` sits under the budget**: ratio 0.48-0.60 "from `p = 29` on", near-miss 0.923 at `p = 13`; "ZM's Conjecture 6 `h_2 < p^2 - p` holds at all 21 values" (L399-400). No mechanism.
3. **The finite one-class sum is positive where the asymptotic function is zero**: "with the optimal level BELOW `z^2` (`C = 0.6` is the grid floor; the finite sum is positive where the asymptotic `f(s)` is zero)" (L221-222).
4. **`X0_1/h(k)` grows** from 5.8 to 18.8 (table L206-214; L222-223).
5. **The `O(1/log y)` term of (6)** "is positive and, at these sizes, comparable to the main term" (L157).

### d. OWNER'S WORDS

No words are attributed to the human. The document states its brief (not quoted, no attribution): "Brief: obtain Iwaniec's 1978 argument with every constant, redo it for the two-class sieve, and decide whether it can give `F(y) <= C_2 y^2` with `C_2 < 1/6`" (L3-5), and the question "is `C_2 < 1/6`" (L295). Followed through; result "`C_2` does not exist by this route" (L7), "the method's `C_2` is infinite" (L295).

### e. CLOSINGS

1. **Branch 3a as a sieve route** - class (iii), with an in-repo finite computation. "Branch 3a is DEAD as a sieve route" (L21); reason: "`f_2(s)` is identically zero for `s <= beta_2 = 4.2664` (Diamond-Halberstam-Richert), while the window statement sits at `s = log(y^2)/log y = 2`" (L13-15). The in-repo support is the certificate table (L305-322), which is a bound on what this certificate proves, not a refuting instance of the machine.
2. **"Improvement of the constant"** - class (iii) ("this is the conjecture"). "any class-count-only bound below `y^2/6` would prove the twin prime conjecture outright (ZM 2017 Theorem 4.1 = the kernel route), so no 'improvement of the constant' can get there." (L18-20; L366-372)
3. **Branch 3** - class (iii). "branch 3 survives only with the real teeth, i.e. as the twin prime problem itself" (L21-22); "Branch 3 stays OPEN only as 'use the teeth', which is the twin prime problem." (L425-426)
4. **Montgomery-Vaughan large-sieve constants** - class (iv) plus a direction reason. "The large sieve bounds the number of survivors from ABOVE ...; a covering statement needs survivors from BELOW ... Applying it to the covering sets themselves reduces to capacity counting, which alignment-rules 6.3 records as near-achievable and slack-free." (L355-358)
5. **Selberg's sieve with explicit weights** - class (iii). "its lower-bound form `Lambda^2 Lambda^-` has, in dimension 2, a sifting limit that is NOT better than DHR's (Franze 2010: superior only for `kappa >= 3`). So `~4.27` stands." (L359-361)
6. **Second-moment / variance arguments** - reason given, none of (i)-(v) exactly. "the remainder is already exact here ... Nothing to gain." (L362-364)
7. **Using the actual teeth inside this method** - closed by scope. "Lemma 1 discards them at step (i). Any route through the teeth has to certify an opening in `(y, y^2]` at every `y`, which is branch 3 proper, not 3a." (L377-378)
8. **`C_2`** - class (iii). "**`C_2` is not a number -- the answer to 'is `C_2 < 1/6`' is that the method's `C_2` is infinite.**" (L294-295)

### f. LOOSE ENDS

1. **The finite exponent**: "the exponent has not yet reached 4.27 at `z = 72` and I do not claim the finite data pins the limit -- it pins the sign of the trend." (L335-336); "the `s = 4.5` rows are cut by the `3e7` cap from `z = 48` on, so the true optimum may be higher" (L325-326).
2. **Optimality of `beta_2`**: "in dimension 2 I have no proof that `beta_2` is optimal for all conceivable sieves and do not claim one" (L373-374).
3. **Sources not obtained**: "DHR 2008 (book), Jurkat-Richert 1965/1969, Vaughan 1976-77 ..., Erdos problem #687 page" (L43-44); `beta_2` is `[SECONDARY]` (L38).
4. **Constants never numerical**: `c_0`, `c_1` (L146-147); (5) "the constant in front, if any, is unreadable" (L129); "last exponent unreadable" (L132).
5. **The `h_2` upper bound**: "I found no published upper bound on `h_2` of any kind ... so even this weak line is, as far as I can find, unwritten." (L291-293). Not written up further.
6. **One class**: "no proof that it stays bounded as `s -> 2` without the 1971 error term" (L224-225); the optimum `C = 0.6` "is the grid floor" (L221-222), so the grid was not extended below it.
7. **Filing instruction**: "Append to `docs/proof-search/agents-shared.md` under 'Prover D'." (L430). The document does not say it was done.
8. **"use the teeth"**: branch 3 left "OPEN only as 'use the teeth'" (L425-426); no step named.

### g. CONSTRUCTION ARGUMENTS

1. **The method cannot see class positions.** "Only `sum_{n|m} lambda_n <= 0` (the lower-bound sieve axiom) and `g(p) <= f(q)` are used. Nothing about which residue class is removed enters, and nothing about the number of classes enters except through `f` and `g`." (L117-119); two-class: "again the class POSITIONS never enter" (L272-273).
2. **The window sits at `s = 2`.** "an opening in `(y, y^2]` is an interval of `~y^2/6` columns sieved by primes up to `z = y`, level `D <= X ~ y^2`, `s = log D/log z <= 2`. So the transferred main term is zero there, for every `C`, and no choice of `X = C y^2` makes `(7)` positive." (L284-286). Stops there; what remains is the `y^{4.27}` bound (L287-289).
3. **A class-count tool bounds `h_2`, and the real teeth are one assignment.** "every one of these tools uses only `|A_d| = 2^{omega(d)} X/d + rho_d`, hence bounds the maximum over all two-class assignments, `h_2` ... (the real teeth being one assignment) `F(y) < (y^2 - y)/6`" (L367-369). **Stops at L373-375:** "in dimension 2 I have no proof that `beta_2` is optimal for all conceivable sieves and do not claim one -- the implication above is what is proved."
4. **The teeth are discarded at step (i).** "Whether the actual teeth could be used: Lemma 1 discards them at step (i). Any route through the teeth has to certify an opening in `(y, y^2]` at every `y`, which is branch 3 proper, not 3a." (L377-378). This is the exact line where the use of the machine's own construction stops in this document.
5. **The first `r` primes are the worst case.** "hypothesis (2) is `p_i <= q_i`, true because the `i`-th smallest of any `r` primes is at least the `i`-th prime" (L162-163); two-class version L272.

---

## 4. research/proof/killer_attack_plan.md (lines 1-134)

Header of the document: "The four killer concepts not yet ruled out: the plan of attack (2026-09-19)" (L1), with statuses added at rounds 99-101 and an addendum at round 104.

### a. OBJECTS

1. **The four killer concepts**: "Everything else in the anatomy is proved bounded, proved to act on one column, or proved to act only through one of these four." (L3-4). Order of work "3, 2, 1, 4" (L6-7).
2. **Killer residue vector**: "At the stretch (p^2, q^2] the residue vector of p - the shifts (p mod h)^2 at every gear h up to p - covers every column except the square's." (L11-12)
3. **`R(p)`**: "the number of columns above p^2 struck by the gears up to p before the first open one - by the stretch rule, the offset of the first twin above p^2." (L21-23). Stretch length "about p x gap / 3" (L23).
4. **Two-prime products (the plugs)**: "A run that the base gears (up to p) cannot finish is continued only by squares of later primes and products of two later primes" (L39-40).
5. **The plug law**: "In the stretch (p_2^2, p_3^2] with base up to p_1 < p_2, the only members open to the base and struck by p_2 are p_2 p_3 and p_2 p_4 (when p_2 p_4 fits below p_3^2)" (L46-48).
6. **Multiplicative interleave**: "For a plug a b to close the base's open column at m, a b = 6m -+ 1, so modulo the base product P the product of the two primes' residues must hit the residue of that member; a dead run needs this at every open column of the base in every period of the span, using primes that exist at the right sizes." (L63-66)
7. **Truncation strays**: "Open columns in a window = the positive main term W x product of (1 - 2/h) plus the signed sum over all tuples of their strays; a kill needs the strays to sum to minus the main term." (L93-94)
8. **Free model / rigid configuration** (addendum): "free two-class runs" against "the rigid configuration"; "The window form is the free-compatible one" (L129-132).
9. **Rigid tools on record**: "the record rule, the loaded record rule (an exact iff via domino cost against the tail count) and the position frontier"; "the domino cost at the actual square-residue core phase vector" (L132-134).

### b. EXACT LAWS (with stated status)

1. Under "Proved" (concept 1): "Killers exist in the residue space from p = 17 and are prime-compatible from p = 29 (entries 100, 101); every stretch to 20000 is alive (entry 100)" (L14-15).
2. Measured (`research/stack/r8/killer_lift_scan.py`): "for the gears up to 17 the square 55^2 starts a 12-column fully struck run, for the gears up to 59 the square of the PRIME 26987 starts a 40-column run struck by those gears alone" (L16-18).
3. Kernel: "`kill_needs_run` proved" (L33); the reduction "`kill needs R(p) >= stretch(p)`, one line" (L27).
4. Measured: "R(p) measured to 200,000 sits at 2 to 5 times (ln p)^2 while the stretch grows like p; the largest share of a stretch ever covered from its square is 0.32 at p = 19 and never a tenth above 1000 (entry 107)" (L33-35).
5. Kernel: "`rough_member_form`, proofs/StretchRule.lean" (L40); "squares are one column per prime and upper members (`square_is_upper_member`, `power_member_side`); a large gear strikes a survivor only through a prime cofactor (`top_gear_cofactor`)" (L42-44).
6. Kernel: "plug law proved (`plug_law`)" (L59).
7. Kernel: "The base's open set is a union of classes modulo P recurring at every common multiple (`open_at_multiple_of_product`, `open_columns_for_any_gears`)" (L68-69).
8. Measured: "the consecutive-prime correlation (0.124 base-open against 0.155 to 0.166 for non-consecutive products, entry 106)" (L87-88).
9. Under "Proved" (concept 4): "The identity is exact (inclusion-exclusion); each stray is at most 2^|T| and is fixed by the window's edges modulo the tuple's period; joint strikes are one class (`joint_strike_class`)." (L96-97)
10. Addendum, cited as on record: "the layered Erdos-Rankin theorem on record gives free two-class runs of length x (log x)^(3 - o(1)), longer than a twin-gear stretch" (L129-130); "the loaded record rule (an exact iff via domino cost against the tail count)" (L132-133).

### c. UNEXPLAINED REGULARITIES

1. **`R(p)` stays near `(ln p)^2`**: "sits at 2 to 5 times (ln p)^2" to 200,000 (L33-34). No mechanism; the concept is closed as "the length is the conjecture" (L31).
2. **Share of a stretch covered from its square**: "0.32 at p = 19 and never a tenth above 1000" (L34-35). No mechanism.
3. **"every stretch to 20000 is alive"** (L15). No mechanism in this document.
4. **Consecutive-prime products are base-open less often**: 0.124 against 0.155-0.166 (L87-88). Named ("the Lemke Oliver / Soundararajan bias"), no mechanism from the machine.

### d. OWNER'S WORDS

none quoted.

### e. CLOSINGS

1. **Concept 1 (killer residue vectors)** - class (iii). Stop criterion written in advance: "close the concept as 'position permits, length forbids, and the length is the conjecture'" (L29-31); "a bound on R(p) of the form R(p) < stretch(p) IS the window statement for that stretch" (L26-27). "**Status (round 101): CLOSED.**" (L33). No refuting instance (the data cited is that no kill occurred to 200,000).
2. **"the realisability barrier"** - class (i). "small lifts DO kill short runs: ... the square 55^2 starts a 12-column fully struck run ... the square of the PRIME 26987 starts a 40-column run ... the realisability barrier is not absolute." (L15-19)
3. **Concept 2 (plugs)** - reduced, then closed through concept 3. "Proof route beyond it: none structural - whether the plugs cover the base's open set is concept 3." (L54-55); "reduced to concept 3, which is closed." (L59)
4. **Concept 3 (multiplicative interleave)** - class (iii). "**Status (round 100): CLOSED.** ... which is the Lemke Oliver / Soundararajan bias, a Hardy-Littlewood-type law outside the machine's rules. No machine rule forces or forbids the covering." (L86-89). The closing was written into the plan beforehand: "if none exists (likely: consecutive primes' residues are free, CRT), the concept is analytic (distribution of products of primes in classes) and is closed as such" (L79-80); "the explicit statement that the interleave is Dirichlet-type distribution, outside the machine's rules" (L83-84).
5. **Concept 4 (truncation strays)** - class (iii)/(iv): closed as "the sieve identity" and as accounting. "Attack. None independent." (L99); "Mark as the sieve identity and route all work through 1 to 3." (L102-103); "concept 4 is the accounting of concepts 1 to 3, not a separate mechanism." (L105-106); "**Status: CLOSED with 1 to 3.**" (L108)
6. **Outcome** - "All four concepts closed: 2 and 3 rest on a conjectural distribution law about primes outside the machine's rules ...; 1 rests on the growth exponent of the run a square can start; 4 is the identity that accounts for the others. No machine rule forces a kill and none forbids one." (L112-115)
7. **The survival lemma at the stretch in the free model** - class (iii) (an outside-named theorem, cited as "on record"). "the layered Erdos-Rankin theorem on record gives free two-class runs of length x (log x)^(3 - o(1)), longer than a twin-gear stretch, so the survival lemma at the stretch is false in the free model and provable only from the rigid configuration." (L129-131)
8. **The window form** - class (iii). "The window form is the free-compatible one and is where parity stops sieves." (L131-132)

### f. LOOSE ENDS

1. **The named next step**: "the next work is the domino cost at the actual square-residue core phase vector, computed exactly per machine." (L133-134). Last line of the document; nothing after it.
2. **Concept 1 experiment range**: planned "R(p) for every prime to 10^6, against p x gap / 3, and the record R(p) against ln^2 p" (L25); the status reports "R(p) measured to 200,000" (L33).
3. **Concept 2 confirmation on real machines**: planned "for real machines, list the columns of each stretch that the base leaves open, and mark which are plugged (by which product) and which are twins; confirm every plug is a product of the stretch's own gear with one of the next two primes" (L50-53), and the stop criterion says "Plug law proved and confirmed on real machines" (L57). The status says only "plug law proved (`plug_law`)" (L59).
4. **Concept 3 experiment question**: "do they show any relation to the base's own residues (p_1 mod h), or are they free?" (L76-77). The status reports the consecutive / non-consecutive rates (L86-88) and does not answer the question about `p_1 mod h`.
5. **"record the exponent gap (entry 80's exponent 2, now exponent 1 against polylog at the stretch)"** (L29-30). The status gives the measurement, not a recorded exponent.
6. **"Concept 3's lemma exists only if a new mechanic is found"** (L121).

### g. CONSTRUCTION ARGUMENTS

1. **A kill needs a long run from the square.** "A kill needs R(p) at least the stretch length, about p x gap / 3. The position question is settled (a square can start a covered run); the whole concept is the growth of R(p) against p." (L23-24). **Stops at L26-27:** "Lemma aimed at: none - a bound on R(p) of the form R(p) < stretch(p) IS the window statement for that stretch. What can be proved is the reduction".
2. **Only squares and two-prime products can continue a run.** "A run that the base gears (up to p) cannot finish is continued only by squares of later primes and products of two later primes (`rough_member_form`...)" (L39-40); "the plugs are exactly the products p_i p_j of near-consecutive primes and the squares - a sparse set fixed in advance by the primes themselves" (L49-50). **Stops at L54-55:** "Proof route beyond it: none structural - whether the plugs cover the base's open set is concept 3."
3. **The base pattern and the plugs are both fixed in advance.** "Since the base pattern above p_1^2 is fixed by p_1 and the plugs are fixed by the primes above p_1, the structural question is whether a consecutive-prime product can ever sit on an open column of the base at all, and how the residues of consecutive primes against the base combine." (L72-75). **Stops at L88-89:** "a Hardy-Littlewood-type law outside the machine's rules. No machine rule forces or forbids the covering."
4. **Strays at a stretch are fixed by square residues.** "For a stretch both edges are squares, so every stray is fixed by (p^2 mod product of T, q^2 mod product of T) - square residues, the location law again." (L99-100). **Stops at L101-103:** "the identity itself adds nothing that is not already in the configuration. Mark as the sieve identity".
5. **Survival is provable only from the rigid configuration.** "free two-class runs ... longer than a twin-gear stretch, so the survival lemma at the stretch is false in the free model and provable only from the rigid configuration." (L129-131). Ends at the named next step, L133-134.
6. **A large gear strikes a survivor only through a prime cofactor** (`top_gear_cofactor`, L43-44); **squares are one column per prime and upper members** (L42-43). Stated as proved; no further step in this document.

---

## 5. research/proof/ladder_attempts.md (lines 1-260)

Header of the document: "Proof attempts for LadderHyp / ChainHyp / SixHyp - every step marked", "Prover lane, 2026-09-20. Written from BRIEF.md only." (L1-3). Steps are tagged PROVED / FALSE / GAP by the document; those tags are reproduced.

### a. OBJECTS

1. **Twin centre and window**: "s = 6c a twin centre (s-1, s+1 prime). N = 4c-1. J = {j : |j| <= 2c-1}, J* = J \ {0}." (L8)
2. **Members of column j**: "L_j = s^2 + 6j - 1, U_j = s^2 + 6j + 1." (L9)
3. **Gears and strike sets**: "G(s) = primes in [5, s-5]. For p in G: S_p = {j in J* : p | L_j U_j} (p 'strikes' j)." (L10); "a_p = -(s^2-1)/6 mod p, b_p = -(s^2+1)/6 mod p (the two struck classes, F1)." (L11)
4. **Rungs and leaves**: "r(s) = #{j in J* : no p in G strikes j} = number of rungs. Leaf <=> r(s) = 0." (L12); a rung is "s^2 + 6j ... a twin centre inside ((s-1)^2, (s+1)^2)" (L28).
5. **Ledger quantities**: "R_B(s) = {j in J* : no p in G with p <= B strikes j} (the B-rough offsets); omega_B(j) = #{p in G, p > B : j in S_p}; T_B = sum_{j in R_B} omega_B(j); X_B = sum_{j in R_B} (omega_B(j) - 1)^+ (the excess strikes)." (L13-15)
6. **Anchor window**: "s = 10008 (10007, 10009 prime), c = 1668, N = 6671, |G| = 1227, r(s) = 160." (L16-17)
7. **`Omega_B`** `= floor(4 ln(s+1)/ln B)` (L54); **`Y_B`** "= sum_j omega(omega - 1) = sum over ordered pairs p != p' > B of |S_p ∩ S_p' ∩ R_B|" (L67).
8. **Free columns**: "The columns whose lower member is s^2 - e^2 = (s-e)(s+e), e coprime to 6, 5 <= e < sqrt(2s-1), sit at j = -(e^2-1)/6 and are composite with no prime needed ('free', k = 0 family ...)" and two upper-member families (L73-78).
9. **`R_mid`, `T_big`, `X_big`**: "R_mid = R_{floor(s/3)}, T_big = sum_{s/3 < p <= s-5} |S_p ∩ R_mid|, X_big = sum_{j in R_mid} (omega_big(j) - 1)^+" (L85-86).
10. **Parent / forest**: "Every twin centre t has at most one parent (F5) ... t is a rung of s iff that multiple is s and s is a twin centre." (L111-113)
11. **`A_n` and ChainHyp**: "A_0 = all twin centres, A_{n+1} = {s : some rung of s is in A_n}. ChainHyp <=> A_n != {} for every n" (L120-121).
12. **K-Hyp**: "among any K consecutive twin centres >= s_0 at least one has a rung" (L125). **NC_K** and **Dich_K**: "(i) NC_K: among any K consecutive twin centres >= s_0, at least one has a rung; (ii) Dich_K: no twin centre s >= s_0 has 1 <= r(s) <= K-1." (L133-134)
13. **The shift `D`**: "D = (t'^2 - t^2)/6 = 2d(t + 3d), the same integer for every gear" (L147).
14. **SixHyp**: "for every twin centre t there is a twin centre in (5(t-1), 7(t+1))" (L173-174). **`K_t`** "= Z ∩ (5(t-1)/6, 7(t+1)/6)" and **`k_p`** "= (p -+ 1)/6 is the column that contains p itself" (L176-179).
15. **Euclid columns**: "every column k = 0 (mod P) has 6k-1 = -1 and 6k+1 = +1 (mod p) for all p <= B: both members B-rough, unconditionally." (L188-189); **Six_P** (L193-194).
16. **Sequential ledger**: "R^{(i)} = columns of K_t unstruck by p_1..p_i; E_i := |S_{p_{i+1}} ∩ R^{(i)}| - (2/p_{i+1}) |R^{(i)}| (the discrepancy ...)"; `Pi_all`, `Pi_{>i}` (L201-206).
17. **LadderHyp**: not defined in a line of its own in this document; GAP A-1 is stated to be "exactly LadderHyp for s >= s_0" (L96), i.e. `r(s) >= 1` via A5.
18. **The GAP statements**: A-1, A-2, A-2a, A-2b (L96-105); B-0 (L129); B-1, B-2 (L162-163); C-1, C-2, C-3, C-4 (L225-233).

### b. EXACT LAWS (with stated status)

1. **A1. PROVED.** "Leaf <=> J* is covered by {S_p : p in G}; j in J* is a rung <=> no p in G strikes j." (L23-29)
2. **A2. PROVED.** "S_p = {j in J* : j = a_p or b_p (mod p)}, a_p - b_p = 3^{-1} (mod p), and for EVERY p in G: a_p != 0 and b_p != -3^{-1} (mod p)." (L31-34); "Measured at s = 10008: ... (0 of 1227 gears)." (L35)
3. **A3. PROVED.** "|S_p| <= 2 ceil(N/p) and >= 2 floor(N/p) (F6). For p > 2s/3: |S_p| in {1, 2} ... For p in (s/3, 2s/3]: |S_p| <= 4." (L37-40); measured "the 370 top-band gears strike 600 columns" (L40-41).
4. **A4. PROVED (exact count for small gears).** "floor(N/P_B) * prod_{5<=p<=B}(p-2) - 1 <= |R_B| <= ceil(N/P_B) * prod_{5<=p<=B}(p-2)" (L43-45); measured `|R_13| = 1979, |R_19| = 1573, |R_61| = 911` (L47-48).
5. **A5. PROVED (the ledger identity).** "For every B: r(s) = |R_B| - T_B + X_B ... Hence leaf <=> X_B = T_B - |R_B| exactly. Checked at all 199 twin centres 60 <= s <= 10^4." (L50-52)
6. **A6. PROVED.** "omega_B(j) <= floor(ln(L_j U_j)/ln B) <= floor(4 ln(s+1)/ln B)" (L54-55); measured distribution on R_61 "{0:160, 1:376, 2:228, 3:80, 4:61, 5:2, 6:4}" (L56-57).
7. **A7. FALSE as a closing step.** "Counterexample s = 10008, B = 61: T_61 = 1350 > 910 = |R_61| - 1." (L59-60); "it proves LadderHyp only where the gears > 61 are too few - roughly s < 900" (L63-64).
8. **A8. FALSE as a closing step**; "The first inequality is PROVED ..., the second fails: at s = 10008, Y_61 = 1828, Omega_61 = 6 (measured max), Y/Omega = 305 < 440 = T_61 - |R_61| + 1 (actual X_61 = 599)." (L66-70)
9. **A9. PROVED** (top band and free columns): "By F3 a top-band gear p = s-e strikes exactly (s+k)^2 - (e+k)^2, and for e < sqrt(2s) these ARE the free columns" (L78-79); ledger at s = 10008 by gear band "(61,141]: 302; (141, s/3]: 819; (s/3, s/2]: 73; (s/2, 2s/3]: 72; (2s/3, s-5]: 84" (L81-82).
10. **A10. PROVED** (split the ledger at s/3): "r(s) = |R_mid| - T_big + X_big, so |R_mid| > T_big is SUFFICIENT for a rung. Measured: it holds at every twin centre 60 <= s <= 10^4 (minimum margin 3 at s = 72); at s = 10008: |R_mid| = 256, T_big = 100, X_big = 4, r = 160." (L85-89)
11. **B1. PROVED** (the forest): at most one parent (L111-113). "Measured to 10^8: 440311 twin centres; 146796 have a multiple of 6 in that interval; 15588 (3.5%) have a twin-centre parent; the longest run of consecutive twin centres with no twin parent is 14201." (L113-115)
12. **B2. PROVED** (what ChainHyp is) (L120-123). **B3. PROVED** (K-Hyp alone gives depth 2) (L125-128).
13. **B4. PROVED (dichotomy lemma).** NC_K and Dich_K give "every twin centre s >= s_0 with a rung is the root of an infinite chain, hence ChainHyp." (L132-137). Measured: "r(s) >= 2 for all twin centres s <= 10^4 (r = 2 at s = 6, 12, 18, 30 only); r(s) >= 21 for 1000 <= s <= 8000 (minimum at s = 1152)." (L140-142)
14. **B5. PROVED** (two consecutive twin centres as leaves): stretches disjoint (a); one shift `D` for every gear (b); for `d = 1` the extra gears t-1, t+1 "strike exactly three columns ... All three are free columns (A9). Hence: if t and t+6 are both leaves, both stretches are covered by the SAME gear set [5, t-5]." (L144-156)
15. **C1. PROVED (kernel).** "SixHyp => twins unbounded" (L173-174).
16. **C2. PROVED** (column form; classes independent of t) (L176-186).
17. **C3. PROVED** (Euclid columns) (L188-199). Measured to `t <= 10^7`: "P = 1 (SixHyp): no failure (minimum 2 twin centres in every window); P = 5: last failure t = 18; P = 35: last failure t = 828 (16 failures); P = 385: last failure t = 11172 (70); P = 5005: last failure t = 175782 (497)." (L194-197)
18. **C4. PROVED** (sequential ledger): "#(twin centres in (5(t-1), 7(t+1))) = |K_t| Pi_all - sum_i E_i Pi_{>i} ... This is an identity" (L201-207).
19. **C5. PROVED** (conditional): "random-size per-gear discrepancy + the product bound => SixHyp for t >= 10^15" (L216); "In the Ladder window the same computation FAILS even with E_i <= 2" (L218).
20. **C-3 partial**: "C-3 is PROVED by exact CRT for the first few gears only ... p = 7 for t >= 10^3, p <= 11 for t >= 1.5*10^4, p <= 13 for t >= 2.4*10^6, p <= 17 for t >= 4*10^8." (L234-239). **C-4** value: "At x = 61 the left side is 2.33." (L233)
21. **GAP table measurements** (L247-254): A-1 "measured min margin 2 at s = 72"; A-2 "measured min 3 at s = 72, 156 at s = 10008"; A-2a "3.26 at s = 10008"; A-2b "3.6 at s = 10008"; C-1 "measured to 10^7: minimum count 2"; C-2 "last failure t = 828, none in (828, 10^7]".
22. **FALSE steps recorded** (L257-260): A7, A8, B1 (parent-side K-Hyp), C5-in-the-Ladder-window.

### c. UNEXPLAINED REGULARITIES

1. **No leaf to 10^4**: "no leaf to s <= 10^4, min positive r = 2 (s <= 30), r >= 21 on [1000, 8000]" (L251; L140-142). No mechanism.
2. **Big gears' strikes mostly miss `R_mid`**: "what is needed is that the big gears' strikes mostly miss R_mid (measured: 1706 strikes in total, 100 on R_mid)" (L91-92); `|R_mid| > T_big` at every twin centre `60 <= s <= 10^4` (L88). No mechanism.
3. **SixHyp window never empty to 10^7**: "minimum 2 twin centres in every window" (L195).
4. **Euclid sub-family thresholds**: last failures 18 / 828 / 11172 / 175782 for `P = 5, 35, 385, 5005` (L195-197). No mechanism for the thresholds.
5. **Measured max multiplicity below the bound**: "Omega = 8, measured max omega = 6" (L55-56).
6. **Orphan runs**: "the longest run of consecutive twin centres with no twin parent is 14201" and 3.5% have a twin-centre parent (L114-115). Measured, no mechanism.

### d. OWNER'S WORDS

none quoted. (The document says it was "Written from BRIEF.md only", L3, and cites facts F1-F7 from that brief; no words are attributed to the human.)

### e. CLOSINGS

1. **A7, "T_B < |R_B| - 1 by A3, so a leaf is impossible"** - class (i). "Counterexample s = 10008, B = 61: T_61 = 1350 > 910 = |R_61| - 1." (L59-60)
2. **A8, the pair-intersection bound** - class (i). "Y/Omega = 305 < 440 = T_61 - |R_61| + 1 ... Any bound on X through pair intersections and a maximum multiplicity loses a factor Omega and does not close." (L69-71)
3. **Parent-side K-Hyp ("among K consecutive twin centres one has a twin parent")** - class (i). "FALSE for K <= 14201" from "the longest run of consecutive twin centres with no twin parent is 14201" (L115-117).
4. **Per-gear counts for A10's inequality** - class (i), a count bound shown too weak by its own numbers. "T_big <= 4 (pi(s-5) - pi(s/3)); this is 3036 at s = 10008 against |R_mid| = 256, so the per-gear counts cannot give A10's inequality" (L90-91).
5. **C5 in the Ladder window** - class (ii), by the document's own argument. "the gears above sqrt(2s) are too many for any per-gear discrepancy bound to be summed." (L220-221); recorded at L259-260.
6. **GAP B-0** - closed as circular. "(Circular as stated; replaced by B4.)" (L130); table row "ChainHyp (with K-Hyp) but circular" (L255).
7. **C3 as a route** - internal reason. "So C3 removes the gears <= B exactly and changes nothing else; it is not a route by itself." (L199)
8. **K-Hyp => ChainHyp** - not closed, marked GAP: "the step 'K-Hyp => ChainHyp' is a GAP" (L128).

### f. LOOSE ENDS

1. **GAP A-1** (L96-97, table L247): test proposed "for each twin centre s <= 3*10^4"; the document reports values only to `10^4`.
2. **GAP A-2, A-2a, A-2b** (L98-105, table L248-250): A-2a and A-2b measured at `s = 10008` only.
3. **GAP B-1 + B-2** (L162-167, table L251): test proposed "extend to s <= 10^5 with a sieve to 10^10 in segments"; not reported as run.
4. **GAP C-1** (L225-226, table L252): test "for every twin centre t <= 10^8"; "measured to 10^7".
5. **GAP C-2** (L227-228, table L253): open above the measured `10^7`.
6. **GAP C-3 + C-4** (L229-233, table L254): the proposed tests ("at t = 10^6 and 10^7 run the sequential sieve on K_t ..."; "product * ln^2 x for x <= 10^7") are not reported as run; "the range 10^7 < t < 10^15 would remain" (L217).
7. **B5(d)**: "the statement that they cannot both be leaves is a GAP." (L159)
8. **A9's reading**: "the covering work of a leaf is done by the gears in (61, s/3]" (L83). Stated once, not followed.
9. Nothing in this document picks up any GAP; the document ends at the GAP table and the list of FALSE steps (L243-260).

### g. CONSTRUCTION ARGUMENTS

1. **A composite member has a gear in `G`.** "A composite member m < (s+1)^2 has a prime factor q <= sqrt(m) < s+1 ... q is not s, s-2, s-3, s-4 ... q = s-1 strikes only j = 0 (F2). So q <= s-5, q in G." (L24-26). Complete (A1).
2. **No gear strikes a lower member at an offset it divides.** "s-1 and s+1 are primes larger than p, so p does not divide s^2 - 1, so s != +-1 mod p." (L32-33). Complete (A2).
3. **A top gear strikes one or two columns.** "the window holds 4s-1 integers, so 4 or 5 consecutive multiples of p; a multiple p*m is a member iff m is coprime to 6; among 4 or 5 consecutive m there are 1 or 2 such" (L38-39). Complete (A3). Its use as a closing count **stops at A7, L59-61**: "FALSE as a closing step ... the sum of the per-gear counts over (61, s-5] exceeds |R_61| as soon as 2 * sum_{61<p<=s} 1/p > 1".
4. **Multiplicity is bounded by size.** "the gears > B striking j are distinct primes dividing L_j U_j < (s+1)^4" (L54-55). Complete (A6); its use **stops at A8, L70-71**: "loses a factor Omega and does not close."
5. **The top band lands on free columns.** "a top-band gear p = s-e strikes exactly (s+k)^2 - (e+k)^2, and for e < sqrt(2s) these ARE the free columns" (L78-79); so "the covering work of a leaf is done by the gears in (61, s/3]" (L83). No further step.
6. **A rung is forced if the mid-rough set outnumbers the big gears' strikes.** "|R_mid| > T_big is SUFFICIENT for a rung" (L87). **Stops at L91-94:** "the per-gear counts cannot give A10's inequality: what is needed is that the big gears' strikes mostly miss R_mid" then "A11. GAP (the point where the argument stops)."
7. **At most one parent.** "the open interval (sqrt(t) - 1, sqrt(t) + 1) has length 2 and contains at most one multiple of 6" (L111-113); consequence "chains cannot be built upward from an arbitrary twin centre, only downward through rungs." (L117-118)
8. **Rungs are consecutive twin centres.** "The rungs of s are consecutive twin centres, so if r(s) >= K then some rung of s has a rung: depth(s) >= 2." **Stops at L127-128:** "K-Hyp gives nothing about depth 3 unless the chosen rung again has >= K rungs. So the step 'K-Hyp => ChainHyp' is a GAP".
9. **Two consecutive leaves share one gear set and one shift.** "gear p strikes offset j' of t' iff it strikes offset j' + D of t with D = ... 2d(t + 3d), the same integer for every gear" (L146-147); "if t and t+6 are both leaves, both stretches are covered by the SAME gear set [5, t-5]." (L155-156). **Stops at L157-159:** "(d) No further constraint between the two coverings follows from F1-F7: each is a covering of its own window by the fixed periodic strike sets, and F1-F7 say nothing joint about two windows 8(t+3) apart. So the statement that they cannot both be leaves is a GAP."
10. **In the Six window the classes do not depend on `t`.** "the two classes are +-k_p where k_p = (p -+ 1)/6 is the column that contains p itself; they are the same for every t" (L178-179); "no gear is in the 1-or-2-strikes regime of F3" (L185-186). Leads to C4/C5.
11. **Euclid columns are rough for the small gears.** "every column k = 0 (mod P) has 6k-1 = -1 and 6k+1 = +1 (mod p) for all p <= B: both members B-rough, unconditionally." (L188-189). **Stops at L197-199:** "the same machine on the reduced line of m, window length |K_t|/P. So C3 removes the gears <= B exactly and changes nothing else; it is not a route by itself."
12. **Why the ladder window cannot be summed gear by gear.** "the error sum is >= 2 * #(gears in (sqrt(2s), s-5]) * (ln p/ln s)^2 ~ 2s/ln s, while the main term is N Pi_all ~ (2s/3) * C/ln^2 s; the gears above sqrt(2s) are too many for any per-gear discrepancy bound to be summed. This is the exact reason A stops at A11 and C does not: the number of gears is sqrt(t)/ln t against a window of t/3 columns." (L218-222)
13. **C-3 holds by exact periodicity for the first gears.** "when prod_{5<=q<=p} q <= |K_t| the rough set R is periodic inside the window and the count in the two classes is 2 |R|/p up to at most 2 prod_{5<=q<p}(q-2) (one partial period)" (L235-237). **Stops at L239:** "For every gear beyond that C-3 is the gap."

---

## 6. research/proof/ladder_closure.md (lines 1-743)

Header of the document: "Node 4.i.a.i - THE LADDER PAST THE WALL: the closure step run as a recursion", parent node 4.i.a (`research/proof/branching_identity.md`) (L1-4).

### a. OBJECTS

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

### b. EXACT LAWS (with stated status)

1. **The closure step is exact when `loss = 0`** ("the parent's Theorem 5, made into a machine", L32-39); gate identities "`sum mult = N`, and `sum mult(new) + loss = (q' - 2) N`" (L41).
2. **Validation from m23's period** (table L156-160): `F = 43, 58, 88` at m29, m31, m37 with loss 0 and over0 0; gates listed L171-197: `F_j` rows, "`sum m` at every rung equals `(q' - 2) N(M)` exactly" and "`sum v m` equals the period" (L175-177); individual multiplicities and absent sets at m29, m31 "Every one exact" (L178-181).
3. **m37 spectrum**: "`|Spec| = 75` and the absent set `{73, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 86, 87}` - **exactly the thirteen holes `cov_spectrum.md` 0a records for m37**" (L182-185).
4. **`31 -> 37` exact**: "`n_J(31 -> 37) = 205,591,124,261 / 12,223,428,142 / 114,732,724 / 70,532 / 216`" with "`sum_J J n_J = 230,382,461,925 = 37 N(m31)`" (L209-210); "`Q*_J(31 -> 37) = 58, 68, 85, 88, 68`" (L211); `C_r(31 -> 37)` and "`n_J = C_{J-1} - 2C_J + C_{J+1}` reproduces the five `n_J` above exactly - the parent's identity, verified at a rung it could not reach" (L214-216); "`F_7(29) = 92`, `F_8(29) = 97`, `F_7(31) = 104`, `F_8(31) = 110`" (L218).
5. **Record witnesses** (table L228-239): `(23, 10, 10)` BAD UP UP; `(18, 10, 30)` BAD DOWN BAD; `(11, 12, 37, 28)` BAD DOWN PAD BAD.
6. **Extended ladder** (table L261-267): `F = 34, 43, 58, 88, 91`; "Measured: `L = 2, 1, 3, 3, 2` and `L_pad = 1, 1, 1, 2, 2` at m19, m23, m29, m31, m37 ... with `L_bare = 3, 3, 1` at the top three" (L273-275).
7. **Order distribution and extremes at all rungs** (table L281-287), exact; "The `31 -> 37` and `37 -> 41` rows are new." (L289)
8. **Budget slack** (table L303-309): slack 14, 20, 16, 7, 38; "No violation at any rung." (L311). Status in section 8: "`F(M + q') <= F(M) + q'` | 5 of 5 ... | measured, no violation" (L619).
9. **`K_m` values** (table L328-334): "Every entry below comes from an unpruned run with `over0 = 0` in which the depth given was exactly consumed, so each is the true value and not a bound." (L324-326). "`K_1 = J_max` at all five rungs, as the record law requires." (L340)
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
20. **Scorecard P1-P8** (L95-104): P1, P4, P5, P7, P8 CONFIRMED; P2 REFUTED; P3 HALF CONFIRMED; P6 "CONFIRMED at the near edge".
21. Cited corpus: ladder "`5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161` at `y = 7 .. 59`" (L71-72); SAT lower bounds "`F(61) >= 171`, `F(67) >= 175`, `F(71) >= 185`, no upper bound past m41" (L531-532).

### c. UNEXPLAINED REGULARITIES

1. **The `Q*_J` peak sits at `J <= 4`**: "The peak is at `J <= 4` at all five rungs, including both rungs where `J_max = 5`." (L294-295); status "measured" (L620); named as the child "not yet proved" (L710-712). A reason in words for the collapse is given (the flank envelope, L552-554) and is not proved.
2. **`F(M + q') <= F(M) + q'`**: 5 of 5, "measured, no violation" (L619). No mechanism.
3. **`K_m` tracks `J_max` and not the rung**: "on machines with `2.1e8`, `6.2e9`, `2.2e11` and `8.5e12` gaps: ordered by `J_max`, not by the machine" (L348-350). Measured, no mechanism.
4. **`K_m - m` grows slowly** (L344-347): reason in words (merges), no law.
5. **The spend is the same at every input depth tried on a rung**: "four input depths at `23 -> 29` all spending 5" (L616; L361).
6. **`L_bare` stays at or below 3 while `L_pad` climbs**: "the bare part stays at or below 3 and the padded part climbs 1, 2, 2" (L275), tied to "docs/proofs/12's `L_bare` cap and docs/proofs/10's open rider" (L276).
7. **`W_1/N` is not monotone**: "falls by a factor of 4.8 from `29 -> 31` to `37 -> 41` while `q'` grows by only 32% - **much faster than `1/q'`** - and then RISES again at `41 -> 43`" (L572-574); "`Z_1/N` ... does the same" (L576-577). No mechanism.
8. **`W_3/N` rises while `W_1/N` and `W_2/N` fall** (L579-582). No mechanism.
9. **`Var - floor` falls at every rung measured** (L577-579).
10. **The record is a very rare event**: "of the `8,499,244,879,125` gaps of m41, exactly **3,052** are fourfold fusions, and the record `F(41) = 91` is one of them" (L297-299).
11. **Dictionary growth**: "The ratio at fixed `K` grows with the rung while the ratio in `K` at fixed machine falls" (L586-588).
12. **The slack's jumps**: 14, 20, 16, 7, 38 (L311-317). A cause is stated ("a race between the record's depth and the gear spacing"); when the record's depth increases is not explained ("entirely a question about **when the record's depth increases**", L547-548).

### d. OWNER'S WORDS

none quoted. (The two quotations in the document are of other project documents: the parent's section 6, L5-6, and `cov_spectrum.md` 0a, L184-185.)

### e. CLOSINGS

1. **"The span-bounded dictionary is the right object because it has no truncation."** - class (i). "it has no truncation and it does not fit. `|V_100(m23)| = 6,819,348` against `N(m23) = 7,952,175`" (L725-727)
2. **"`K_m - m` is bounded by a function of `J_max` alone."** - class (i). "REFUTED at `23 -> 29`: `K_9 - 9 = K_10 - 10 = K_12 - 12 = 5 > 2(J_max - 1) = 4`." (L728-731)
3. **"A deeper base dictionary buys more rungs."** - class (i). "It buys one, and only with the prune: unpruned, `K_0 = 17` reaches m37 exactly and returns `F(41) >= 90`; pruned at `theta = 89`, `K_0 = 21` reaches `F(41) = 91`." (L732-735)
4. **"The truncated closure gives a usable interval past the wall."** - class (i). "REFUTED as pre-registered: `[91, 180]` at m41, budget 129 strictly inside." (L736-739)
5. **"Computing the whole dictionary is the way to the record."** - class (i). "Half refuted by 4.4: the pruned ladder, which throws away 99.99999997% of the mass at m41, gets the record and the unpruned one does not" (L740-743)
6. **The branch as a route** - closed by a pre-registered statement, no refuting instance (none of (i)-(v) exactly). "A recursion computes; it does not bound." (L89-90); "Nothing above bounds anything ... The residual is node R1.2's chain statement, unchanged." (L602-604); "**INSTRUMENT, exact, with a measured wall; not a route.**" (L692)
7. **`F(43)`** - stopped on the lane budget, with a measured reason. "`F(43) = 103` is out of reach on this budget" (L472-473); "the branch stopped rather than exceed it" (L147-148); reasons 1-2 at L487-496.
8. **The lap-phase transfer / multi-gear form** - stopped under the stop rule (L106-110). "this branch does not attempt the multi-gear form, and the sub-question is stopped here." (L597-598)
9. **The upper bound from truncation** - "Upper bound, rigorous but useless." (L524)

### f. LOOSE ENDS

1. **The named child**: "**the `Q*_J` peak sits at `J <= 4` at every rung, including the two rungs where `J_max = 5`.** ... If 'the peak is at `J <= 4`' could be proved for every machine, the record law's maximum would be over four depths instead of `L + 2`" (L710-719). Not picked up in this document.
2. **The functionals**: "Nothing here is claimed monotone; they are listed so the next branch can test them." (L561-562); "Those two crossings are the cleanest things here for the next branch to test for monotonicity." (L582-583; L671-673)
3. **`F(43)`** not reached (L472-473); "The next rung needs the m29 dictionary at depth 19-21" (L734-735) (section 5.1 says "depth 18", L484-485; both as written); `|D_18(m29)|` is "extrapolat[ed]", not measured (L489-490).
4. **The multi-gear form** of the same identity: "not attempt[ed]" (L597-598).
5. **Outside prior art**: "Not checked (no web access this round)." (L686)
6. **The `41 -> 43` row** is partial: `W_1/N` and `Z_1/N` only, "computed on a dictionary missing `3,052` of `8.5 x 10^12` openings" (L570, L574-576).
7. **"docs/proofs/10's open rider"** (`L` bounded), "that this branch watched grow (`L_pad = 1, 2, 2` ...)" (L276, L714-716).
8. **The residual**: "node R1.2's chain statement, unchanged" (L604).
9. **`F_4(37)`** "is out of reach" (L526-527).

### g. CONSTRUCTION ARGUMENTS

1. **Span is conserved by fusion, so the span-bounded set is closed.** "the span of `m` new gaps equals the span of the old gaps they fuse, so 'the input window ran out' and 'the next new gap would leave the span cap' are the same event." (L388-390). **Stops at L398-403:** "And it is unusable above the small machines. `|V_S(M)|` counts distinct patterns in a window of `S` columns, which saturates at `N(M)`".
2. **A short window cannot be the ancestor of a long gap.** "If the whole stored window of a row spans less than `theta`, then no sub-run of it spans `theta` or more, so that row cannot be the ancestor of a gap of size `>= theta` at ANY later rung." (L411-413). **Stops at L491-496:** "the threshold prune stops working exactly there ... at depth 18 it is worth close to nothing."
3. **Both flanks of a record must be BAD.** "they must be, or they would strike an endpoint and the fusion would not stop there." (L251-252; L556-557; "forced", L621). No further step.
4. **`K_m - m` counts merges.** "`K_m - m` counts the MERGES inside a run of `m` new gaps, and a longer run has more chances to merge, so nothing depending on `J_max` alone can bound it." (L343-344). Ends with "What survives is that it grows **slowly**" (L344-345).
5. **`L(m37) = 2` forces `J_max = 4`.** "the fourth is exact because `L(m37) = 2` forces `J_max = 4`, so the entire mass that a depth-3 dictionary cannot place - measured as `over0 = loss = 3,052` - is `n_4`, and `n_5 = 0`." (L458-460). Complete.
6. **A truncated run only emits real windows.** "Every window a truncated run emits is a genuine `(window, phase)` pair of the real machine, so its largest value is a realised gap." (L511-512). The upper side **stops at L526-527:** "`F_4(37)` is out of reach and the free bound `F_4 <= 2 F_2 = 180` is all there is".
7. **The flank envelope.** "a legal word of length `J - 2` forces its middles into the two letter classes, of sizes about `q'/3` and `2q'/3`, so past the peak each extra letter costs more span than the two flanks can return." (L552-554). **Stops at L710-713:** named as the child, "the lowest-order interaction not yet proved".
8. **What the record costs to certify.** "to certify a record of size `v` the instrument must resolve the base-side machine's opening pattern over stretches of length `v`, and the number of distinct such patterns is within a small factor of the machine's own opening count" (L498-500). Ends "The ladder buys rungs by forgetting; the record is the one thing that cannot be forgotten." (L501-502)
9. **The threshold is free.** "`F(M + q') >= F_2(M) > F(M)` with no computation (`alignment-rules.md` 3.7, 'the lower side is forced'), so `theta = F(M) + 1` is a valid lower bound" (L416-418). Complete.
10. **The record is a maximum over the old dictionary.** "`F(M + q') = max_J Q*_J(M)` is a maximum over the old dictionary's realised windows; this branch gives a faster and more informative way to compute that maximum, not a reason it cannot be large." (L602-604). **This is the line where the document stops toward the root:** "The residual is node R1.2's chain statement, unchanged." (L604)
11. **The slack as a race.** "A unit of record depth is worth roughly one middle gap of `M` ... while a rung of budget is worth `q' - q'_prev`, which is 4 to 6. So the budget question is, at least on these five rungs, entirely a question about **when the record's depth increases**" (L545-548). No further step.

---

## 7. research/proof/ladder_proof_map.md (lines 1-455)

Header of the document: "The twin ladder: proof map, audit and certificate (2026-09-19)", "Laboratory rounds 1-9 (tree nodes R5.f.i-x; math lane on Opus with fresh context, PM the manager, Lean closing behind)" (L1-4); section 0 is dated 2026-09-20 11:00 (L7).

### a. OBJECTS

1. **Twin centre** `s`: "`6 | s`, `s - 1` and `s + 1` both prime (the twin `(P, P+2)`, `s = P + 1 = 6c`)." (L106)
2. **Stretch of a twin**: "the columns strictly between `P^2` and `(P+2)^2` are exactly `6c^2 + j`, `|j| <= 2c - 1`, with members `s^2 + 6j - 1` and `s^2 + 6j + 1`; the centre member is `P(P+2) = s^2 - 1`" (L107-109).
3. **Rung** `s -> s'`: "a twin centre `s' = s^2 + 6j` inside the stretch" (L111).
4. **Base-open offset at depth x**: "neither member has a prime factor `<= x`; canonical depth `x = floor(sqrt s)`." (L112)
5. **LadderHyp**: "every twin centre has a rung." **NearTwinHyp B**: "a rung among the first `B(s)` base-open offsets ordered by `|j|`." (L113-114)
6. **RegionHyp**: "a twin centre between every pair of consecutive prime squares, p >= 5" (L22; L383-384). **WindowHyp**: "twin centre in [q,(q+1)^2), all q >= 6" (L25); "for every `q >= 6` a twin centre `u` with `q <= u - 1` and `u + 1 < (q+1)^2`" (L386).
7. **DepthHyp**: "the (5,7) tree has a node at every depth" (L28); "`Depth n s`: the nodes of the rung tree from 6 by depth." (L254); `treeNodes` (L365).
8. **ChainHyp**: "chains of every finite length, any root" (L31); "for every n there are twin prime pairs P_0, ..., P_n, each strictly between the squares of the previous" (L317-318).
9. **AlmostAll c delta eta**: "eventually in X, the twin centres up to X number at least X^(1-eta) and the twin centres up to X with fewer than c s/(log s)^2 rungs number at most X^(1-delta)." (L344-345)
10. **NoConsecutiveLeaves / NoSingleRung**: "of two consecutive twin centres one has a rung"; "a twin centre with a rung has a second." (L393-394)
11. **ProductRung, ProductHyp, SixHyp**: "`ProductRung s t u`: a twin centre `u` strictly inside `((s-1)(t-1), (s+1)(t+1))`. `ProductHyp`: every twin centre `t` has a product-rung with some twin centre `s <= t`." (L372-373); SixHyp "a twin centre in `(5(t-1), 7(t+1))` for every twin centre `t`" (L375).
12. **ShortInterval theta**: "eventually in x, a twin pair with both members in (x, x + x^theta]." (L355)
13. **CoveringHyp**: "two free classes per gear 5..q never cover the q^2/6 columns of the window of q" (L42); `Gear`, `Struck`, `FreeCovers`, `FreeUncoverable` (L416).
14. **MaxGapHyp / MaxGapBelow**: "`MaxGapBelow q L`: every run of `L` columns holds a column no gear `5..q` strikes. `MaxGapHyp`: for every prime machine `q` this holds with `L` the window's column count." (L429-430)
15. **`F(x)`**: "the longest run of consecutive columns struck by the primes `<= x`" (L155-156); "the rigid covering record F(q)" (L67-68).
16. **Record pigeonhole (L3)**: "L columns -> >= L/(F+1) open" (L129).
17. **Index and the cube bound**: first-twin index among base-open offsets (L159-160, L226); "B(s) = ceil(0.0695 (ln s)^3)" (L229); "NTH_61" (L234); "W(61) = prod_{5<=g<=61}(g-2)/g = 0.137565" (L225).
18. **Path**: "a sequence of twin centres each a rung of the previous" (L240-241).
19. **Universal clearance classes `U_g`** (L262-263); the class "`j ≡ 0` of the lower member" (L408).
20. **Leaf**: "a twin centre s whose stretch holds no twin" (L290).
21. **Offset families**: "f(c) = kc + r, k in {0, +-1, +-2}; members s^2 + ks + 6r -+ 1." (L271)
22. **The certificate**: "Per rung: `j_k`, `s_{k+1} = s_k^2 + 6 j_k`, the bound `|j_k| <= s_k/3 - 1` ..., and Lucas/Pratt certificates for both members." (L210-211)
23. **Product forest** (L66, L378); **rung forest** "with unique parents" (L264-265).
24. **`G_1(q)`**: a run of machine q with a single hole (L451-453).

### b. EXACT LAWS (with stated status)

Kernel ("in the Lean kernel with no sorries and only the standard axioms", L9-11):

1. **The lattice** (L21-47): `ladderHyp_of_regionHyp` (LadderRegion.lean); `depthHyp_of_ladderHyp` (LadderDepth.lean / LadderRegion.lean); DepthHyp `<==>` `treeNodes.Infinite` (LadderInfinite.lean); `chainHyp_of_depthHyp`; `twins_unbounded_of_chains`; AlmostAll -> ChainHyp (LadderAlmostAll.lean); NoConsecutiveLeaves + NoSingleRung (+ 6 -> 30) -> ChainHyp (LadderDichotomy.lean); LadderHyp -> ProductHyp -> twins unbounded and SixHyp -> ProductHyp (LadderProduct.lean); ShortInterval theta -> exponent-e chains -> twins unbounded (LadderShortInterval.lean); CoveringHyp -> window twin -> twins unbounded (LadderCovering.lean); MaxGapHyp -> window statement -> twins unbounded (LadderMaxGap.lean).
2. **Map lemmas** (L127-138): "[L1] normal form KERNEL, PROVED"; "[L2] twin gears strike only the centre KERNEL, PROVED" (`twin_gear_strikes_centre_only`, L110); "[L3] record pigeonhole ... KERNEL, PROVED (LadderBase.lean), conditional on a run bound F"; "[L4] min-gap: strikes of one gear >= (g-1)/3 apart PROVED (kernel: ManyBody.teeth_separation)"; "[L5] square-phase eligibility (g | s^2 - A => A square mod g) PROVED (KillPositions.lean form)"; "[L6] rung_gt"; "[L7] twinCentre_unbounded"; "[L8] twins_unbounded_of_ladder"; "[L9] NearTwinHyp -> LadderHyp"; "[C] canonical ladder certified, six rungs to 48 digits KERNEL (LadderCertificate.lean, LadderPratt.lean)".
3. **The certificate** (L210-219): chain "`6 -> 30 -> 882 -> 777978 -> 605249768610 -> 366327282402458541331692 -> 134195677832370611289419659133121237872763586710`"; `twins_unbounded_of_ladder_above` ("the hypothesis is assumed only above `10^47`").
4. **Path and depth forms**: `twins_unbounded_of_path`, `path_of_ladderHyp_above` (L240-242); `twins_unbounded_of_depth`, `Depth.ge`, `depthHyp_of_path`, `depthHyp_of_ladderHyp` (L255-257); `Chain.ge`, `twins_unbounded_of_chains`, `chainHyp_of_depthHyp` (L315-316).
5. **`chainHyp_of_almostAll`** "(0 < c, 0 < eta, 2 eta < delta < 1)", `twins_unbounded_of_almostAll`, "Standard axioms only; 0 sorries." (L345-348)
6. **`rungPow_of_shortInterval`** "(e >= 3, theta <= 1 - 1/e)", `chainsPow_of_shortInterval`, `twins_unbounded_of_shortInterval` (L356-359).
7. **`infinite_iff_depthHyp`**, `twins_unbounded_of_infinite` (L365-368).
8. **`productRung_gt`**, `productHyp_of_ladderHyp`, `twins_unbounded_of_product`, SixHyp implies ProductHyp (L373-375).
9. **`consecutive_of_twinCentre`**, `ladderHyp_of_regionHyp`, `twins_unbounded_of_region`, `windowHyp_of_ladderHyp`, `windowHyp_of_regionHyp` (L384-388).
10. **`good_step`**, `chainHyp_of_dichotomy`, `depthHyp_of_dichotomy`, `twins_unbounded_of_dichotomy` (L394-396).
11. **`lower_member_rough`**, `upper_member_iff` (L406-408); `UniversalClearance.lean` (L263).
12. **`struck_classes`**, `exists_unstruck`, `prime_of_unstruck_member`, `window_twin_of_free_uncoverable`, `windowStatement_of_coveringHyp`, `twins_unbounded_of_coveringHyp` (L417-421).
13. **`window_twin_of_maxGap`**, `windowStatement_of_maxGapHyp`, `twins_unbounded_of_maxGapHyp`, `maxGapBelow_of_freeUncoverable` (L430-432).
14. **Field lemmas** (LadderFields.lean): `no_adjacent`, `strike_distance` / `strike_distance_ge`, `gear_count`, `holes_in_covered_run`, `thin_band`, `five_consecutive`, `four_consecutive` (L439-445).
15. **Widening** (LadderWidening.lean): `widening`, `twin_slot_persists`, `struck_periodic`, `tooth_of_class`, `align_single_hole` ("so G_1(q) <= F(q')"), `not_maxGapBelow_of_single_hole` (L449-454).
16. **`leaf_is_sieve_data`** (L291).
17. **Audit of the kernel**: "No vacuous hypothesis, misplaced endpoint, unsafe subtraction or reversed implication was found in the eleven ladder files (audit 2026-09-20)." (L93-94)

Measured ("exact, every object in range", L57):

18. "Every twin centre to 10^6 has a rung, at least 3 from s = 42" (L57-58); "no leaf to 10^7, minimum positive rung count 2 (s <= 30), at least 21 on [1000, 8000]" (L398).
19. "the rung count is 1.3203 s / ln^2 s on the mean with a sub-Poisson spread (0.82) that belongs to any window of that length, not to the ladder" (L58-59).
20. "the rung-poor set at c = 1.0 is empty above s = 3,540 (to 10^5)" (L59-60).
21. "the first rung sits within 0.69 (ln s)^2 of the centre among the 61-rough offsets to 10^7 with a geometric tail, and within the cube envelope 0.07 (ln s)^3 to s ~ 10^200" (L60-62).
22. "the forest carries no structure beyond residues (inherited local factor identically 1; every absent residue pair forced)" (L62-63).
23. "every exact law on the record holds equally for the parity-twisted companion sets - only 'the members are prime' separates the twins" (L63-64).
24. "the 3,398 regions between consecutive prime squares to 10^9 are never empty and the twin stretches are the binding case" (L64-66; L389).
25. "the product forest has three roots to 10^6" (L66); "exactly three roots (6, 12, 18) to 10^6 and no empty window over 20,100 pairs" (L378-379).
26. "at level s/3 the rough columns of a stretch are about 60% rungs and 40% large-semiprime columns, share falling as 8.8/ln N" (L66-67).
27. "the rigid covering record F(q) = 34, 88, 91, 103, 118, 145, 160, 179, 213 at q = 23..67 (F(71) in [222, 259]) fits 0.17 q ln^2 q and beats the window q^2/6 by 2.5x or more at every computed q." (L67-69); "[L3a] ... exact to x = 61 (F = 179); measured 0.7 x ln x" (L130).
28. Covering form: "OEIS A072753 is below the window at every known `q <= 73` (tightest 24 against 26 at `q = 13`), ratio about `8.4 ln q / q`." (L423-424)
29. **The audit table** (L169-196), 25 claims with status (PROVED / MEASURED-HELD / REFUTED / WITHDRAWN / OPEN), e.g. "index <= ceil(4 ln P) | MEASURED-HELD to 10^6 (max ratio 3.29)" (L189); "6|j| < 20 (ln P)^2 | MEASURED-HELD (worst 10.3)" (L176).
30. **Round 10** (L223-236): "L3@61 ... every twin's stretch holds >= (4c - 1)/180 61-rough offsets, no open input"; "mean first-twin index 0.0695 (ln s)^2 (measured 0.85-0.94 of it from ln s >= 7)"; "Predicted maximum to 10^6: 85-120 and i/(ln s)^2 in [0.45, 0.63]; observed 107 and 0.598."; "The mean tier 0.76 (log N)^2 equals the average twin gap (log N)^2/(2 C_2) = 0.757 (log N)^2 to three digits."
31. **The (5, 7) tree**: "depths 0-3 hold 1, 2, 5, 182 nodes" (L281); "all 2,619,059 depth-4 nodes" (L298); sampled depth 4 and 5 nodes "every node has a rung" (L306-309); "chains of length 8 by search (400-digit members) and 6 by certificate" (L319-320); "ten rungs to a 756-digit twin lower (BPSW), six Pratt-certified" (L309-310).
32. **Universal clearance**: "4 x 10^30 guaranteed 109-rough candidates against 8.9 x 10^4" (L264); cyclotomic offsets "(0.89 measured, 0.878 predicted)" (L267).
33. **Pricing theorem** and **conservation law**, stated as theorems of the random lane (L274-280): "for irreducible pairs the rung density at the family is K_f x 1.98/(ln X)^2 with K_f a finite Chebotarev constant"; "every gear strikes exactly two of every g consecutive offsets, so the singular series averages exactly 1 over the window".
34. **Conditional map** (L324-340): LadderHyp from "the standard Hardy-Littlewood short-interval conjecture in lower-bound form"; ChainHyp from "a power-saving almost-all hypothesis".
35. **Prior art register** (L71-79), cited from tree node R5.f.xxxi: e.g. "The largest known maximal twin gap is 35,640 near 7 x 10^16, so SixHyp and LadderHyp hold to 10^16 by computation."

### c. UNEXPLAINED REGULARITIES

1. **Every twin centre has a rung**, to 10^6 ("at least 3 from s = 42", L57-58), no leaf to 10^7 (L398). This is the open node H.
2. **Rung count law**: mean "1.3203 s / ln^2 s" with "sub-Poisson spread (0.82)" (L58-59).
3. **Rung-poor set empty above s = 3,540** (to 10^5) (L59-60).
4. **First-rung index**: within "0.69 (ln s)^2" to 10^7 and "the cube envelope 0.07 (ln s)^3 to s ~ 10^200" (L60-62); "index <= ceil(4 ln P)" held to 10^6, max ratio 3.29 (L189).
5. **Regions never empty**: 3,398 regions to 10^9 (L64-66).
6. **Product forest**: "exactly three roots (6, 12, 18) to 10^6 and no empty window over 20,100 pairs" (L378-379).
7. **The 60% / 40% split** at level s/3, "share falling as 8.8/ln N" (L66-67).
8. **The rigid record under the window**: `F(q)` "fits 0.17 q ln^2 q and beats the window q^2/6 by 2.5x or more at every computed q" (L68-69; L434-435).
9. **`A072753` under the window** at every known `q <= 73`, "ratio about `8.4 ln q / q`" (L423-424).
10. **"0.97/0.82 asymmetry unexplained"** (L185) - the document's own word.
11. **Reuse residual**: "residual +5 to +7% (two to three sigma) OPEN" (L192).
12. **Steered index** "4.53 +- 0.21 against a stated band 3.6-4.4: marginally above" (L193).
13. **Bound tiers**: "MEASURED-HELD (8 exceptions, last s = 12,162)" (L196).
14. **Mean tier equals the average twin gap "to three digits"** (L235-236).
15. **Far-out samples**: at depth 4 and 5 "every node has a rung; the 61-rough index mean 80 and 205 against the mean law 51-62 and 203-247" (L306-308).
16. **"6|j| < 20 (ln P)^2"**: "MEASURED-HELD (worst 10.3); fitted constant, factor-2 margin" (L176).
17. **"clean rungs at 13"**: refuted as stated at 17, 29, 41, 269 and "holds from 271" (L180).
18. **Parity-twisted companions**: "every exact law on the record holds equally for the parity-twisted companion sets" (L63-64).
19. **"single-plug column | MEASURED-HELD; gate not established"** (L172); **"steering s' = 0 mod Q | MEASURED-HELD above thresholds"** (L184); **"no impossible block | MEASURED-HELD; the CRT sentence was heuristic, not a proof"** (L194).

### d. OWNER'S WORDS

1. Attributed to the owner, not quoted verbatim: "`WindowHyp`: for every `q >= 6` a twin centre `u` with `q <= u - 1` and `u + 1 < (q+1)^2` - the owner's window statement on `[q, (q+1)^2)`." (L386-387). Followed through to a kernel definition and two kernel implications into it: "`windowHyp_of_ladderHyp` (the largest twin centre `<= q` has a rung past `q` below `(q+1)^2`), `windowHyp_of_regionHyp`. Standard axioms; 0 sorries." (L387-388). In the lattice WindowHyp stands as a hypothesis implied by LadderHyp (L25); the document gives no proof of it.

(The document also mentions "Corrections to the brief: the count identity carries the singleton (s+1)^2 - 2, and Baker-Harman-Pintz points the other way", L298-299; the brief's words are not quoted and not attributed to the human.)

### e. CLOSINGS

From "What is closed" (L96-102) and the sections behind it:

1. **Free covering against the STRETCH** - class (i). "the record F(s) ~ 0.17 s ln^2 s exceeds the stretch's 2s/3 columns from s ~ 40 on" (L96-97).
2. **Composite-forcing offset families and cyclotomic offsets** - class (iii)/(iv): "priced by the singular series" (L97-98); "priced exactly by the singular series (0.89 measured, 0.878 predicted) - no gain" (L266-267); pricing theorem "no fixed family or finite union yields a rung at all but finitely many twin centres" (L274-276).
3. **Moving offsets** - closed by the conservation law, a statement about a mean (nearest class (iv)). "offset selection redistributes E[T(s)] = 1.32 s/(ln s)^2 and cannot raise it ... Moving offsets closed." (L277-280)
4. **Almost-prime rungs** - class (iii) with a one-line reason. "(do not iterate)" (L98); "Chen-type almost-prime rungs exist for large e but do not iterate (an almost-prime centre has no stretch) - the parity wall's exact shape here." (L337-338)
5. **A finite tree by contradiction** - class (iii). "(a leaf is sieve data)" (L98-99); "Counting never refutes it ...; no exact law of the machine is violated; no proved theorem touches it (BHP is silent ...; Legendre is open even under RH; Selberg's parity obstruction applies in full; bounded-gap results give neither gap 2 nor localisation)" (L292-296).
6. **Primes-only hypotheses** - class (iii). "(none reaches any form)" (L99); "No primes-only hypothesis (RH, density, pair correlation, variance) reaches any form; EH/GEH give 12 and 6" (L336-337).
7. **Near-gear confinement** - internal reference. "(the difference-of-squares families again)" (L99-100).
8. **The Euclid device** - internal level argument. "(universal clearance class 0 in kernel form, level ln s)" (L100-101); "It supplies base-open offsets at level about `ln s`; a rung needs level `s`." (L411-412)
9. **The covering route to the WINDOW** - class (iii). "(rediscovery; its hypothesis sits at the dimension-2 sifting limit)" (L101-102); "Its conclusions were already on the record, including that Conjecture 6's exponent 2 sits below the dimension-2 sifting limit." (L85-87)
10. **Every route to a hypothesis** - class (iii). "Every route to proving one of them meets the same obstruction: a lower bound for a set sifted by all gears up to the square root of its height, which sieve methods cannot give (the parity phenomenon; in covering form, the dimension-2 sifting limit)." (L13-15)
11. **The reduction itself** - class (iii) ("this is the conjecture"). "Depth cancels ... ordering, steering and the one-level-down candidates move nothing from measured to proved. The reduction is complete as a reduction; the open node is the conjecture localised to the squares of twin centres." (L237-239)
12. **The index law as a provable statement** - class (iii). "the index law cannot be proved as stated (it implies twins in short intervals)" (L204-205).
13. **AlmostAll and ShortInterval as routes** - internal reason (they contain a twin count). "`AlmostAll` and `ShortInterval` contain a twin count and are therefore theorems about the SHAPE of the twin set (chains, exponent-e rungs), not routes to infinitude." (L90-92)
14. **LadderHyp / DepthHyp from almost-all statements** - by argument. "LadderHyp and DepthHyp cannot follow from any almost-all statement; root-freeness is the whole difference." (L335-336)

From the audit (L169-196):

15. **Square-scale transfer as an inductive step** - "WITHDRAWN (lands one level short)" (L171). Reason given, no instance quoted.
16. **Locator with the y-rule** - "FAILS ASYMPTOTICALLY (yield -> 0); fixed y REFUTED" (L179). No instance quoted in this document.
17. **Clean rungs at 13** - class (i). "REFUTED as stated (17, 29, 41, 269); holds from 271" (L180).
18. **Count ratio >= 1/2** - class (i). "REFUTED at P = 71 (0.472)" (L181).
19. **Progression form M <= 4 sqrt c** - class (i). "REFUTED (19 short progressions)" (L182).
20. **Index <= 24** - class (i). "REFUTED (29, 34); a constant cannot bound a geometric tail's maximum" (L187).
21. **Reuse (2/g)^2 per pair** - class (i). "REFUTED by a factor 2; wrong model, and the refutation line was set around the wrong model" (L191).
22. **"The record pigeonhole supplies the candidate list unconditionally"** - withdrawn by the serious flag. "is wrong as written ... Read every 'unconditional' of those rounds as 'conditional on `F(x) = O(x^(2-e))`, open'." (L198-202). Later, round 10 instantiates it at depth 61 with the exact record: "no open input. L3a leaves the map." (L223-224)
23. **L4, L5** - "they closed the covering and rigidity routes (rounds 6-8) and are used by nothing in the theorem." (L143-145). The closing itself is not quoted here.

### f. LOOSE ENDS

1. **H, the ladder hypothesis**: "*** OPEN *** measured at every twin lower to 10^6" (L139); "The one open lemma, in three vocabularies" (L49-55).
2. **"0.97/0.82 asymmetry unexplained"** (L185). Nothing later picks it up.
3. **Reuse residual "+5 to +7% (two to three sigma) OPEN"** (L192).
4. **"k = +-2 upper (s +- 1 - v)(s +- 1 + v) at j = +-2c - 6t^2 [new, to be excluded in the universal-list statement]"** (L272-273). Not picked up later in the document.
5. **The existential-per-level form**: "The route's one asset: the existential-per-level form - a lower bound for twins in the union of a level's ~10^16 stretches, one parameter per node - which is where a proof would have room the direct statement lacks." (L299-302). Later sections give the conditional kernel theorem AlmostAll -> ChainHyp (L342-351); no unconditional step follows.
6. **"depth 4 (~1.3 million nodes near 10^12) computing"** (L282). Later lines give "all 2,619,059 depth-4 nodes" (L298) and a sample of 30 depth-4 nodes (L306); the full depth-4 result is not reported.
7. **The certificate stops at six rungs**: "Rung 7 (96 digits) is a GNFS computation; rung 8 (190) needs ECPP and has no Lean checker." (L215-216)
8. **Effectivity**: "Every conditional theorem gives 'exists S_1, LadderHyp above S_1'; the certified prefix closes the gap only with an effective x_0." (L339-340)
9. **`F(71)`** only bracketed: "F(71) in [222, 259]" (L68-69).
10. **The field proof draft**: "the draft's one open lemma is E4." (L455). Last line of the document.
11. **Gaps from the written attempts**: "gap A-2 ... for the square window; gap C-3 ... for SixHyp at t >= 10^15" (L399-402).
12. **"canonical ladder predictions | held on nine rungs (too few to test a law)"** (L188); **"single-plug column | ... gate not established"** (L172); **"s0 and the interval lengths are estimates from measured laws"** (L196).
13. **"The square ladder alone would need theta <= 1/2."** (L361)
14. "Next kernel target: the almost-all -> ChainHyp theorem." (L340) - this one IS picked up, in section 13 (L342-351); listed for completeness.

### g. CONSTRUCTION ARGUMENTS

1. **The twin gears strike the stretch only at the centre.** "the only member of that range divisible by `P` or `P + 2` is `P(P+2) = s^2 - 1` (proved, formalised)" (L150-151; L109-110). Complete.
2. **A rung climbs, so the ladder gives infinitely many twins.** "the ladder hypothesis implies twin primes above every bound, by induction from `(5, 7)`, since a rung strictly increases the centre." (L153-154). **Stops at L157-158:** "The single open ingredient of the ladder itself is the ladder hypothesis".
3. **Record pigeonhole.** "a window of `L` columns contains at least `L/(F(x)+1)` base-open offsets ... so each rung's search is a bounded explicit list PROVIDED `F(x) = O(x^(2-e))`, a two-class Jacobsthal bound stronger than any proved." (L154-157). **Stops at L199-201:** "instantiating it at depth `x` needs an upper bound on `F(x)`; exact values stop at `x = 61`, and to guarantee even one base-open offset one needs `F(x) < 2x^2/3`, a two-class Jacobsthal bound of exponent 2 against the proved 4.266." Resumed at fixed depth: "the pigeonhole instantiated at depth 61 with the exact record F(61) = 179 ... no open input" (L223-224).
4. **Conservation of strikes.** "every gear strikes exactly two of every g consecutive offsets, so the singular series averages exactly 1 over the window; offset selection redistributes E[T(s)] ... and cannot raise it". **Stops at L280:** "The only escape is an offset set growing with s (A_B) as a uniform guarantee. Moving offsets closed."
5. **A leaf is sieve data.** "every composite member has a prime factor <= s - 1 (kernel `leaf_is_sieve_data`), so the leaf is a two-class covering of the window by the gears 5..s-1 with no analytic remainder." (L290-292). **Stops at L292-294:** "Counting never refutes it (capacity exceeds the window from s = 19 ...); no exact law of the machine is violated; no proved theorem touches it".
6. **Depth needs no Konig.** "a node at depth n is a twin centre >= 6 + 2n (`Depth.ge`), so no Konig argument is needed" (L255-256); "The tree is finitely branching (the window is finite), so by Konig the depth form is equivalent to the existence of an infinite path and strictly weaker than the ladder hypothesis above any bound: a childless node does not kill it." (L257-260). Complete as a reduction.
7. **A finite tree has an empty level.** "a node at depth k is below 8^(2^k) and a missing level empties all levels above it, so a finite tree is exactly one with an empty level" (L366-367). Complete.
8. **The Euclid device.** "a gear `p` dividing the offset `j`, other than the twin gears, never strikes the lower member `s^2 + 6j - 1 = (s-1)(s+1) + 6j`" (L406-407). **Stops at L411-412:** "It supplies base-open offsets at level about `ln s`; a rung needs level `s`."
9. **Almost-prime rungs do not iterate.** "(an almost-prime centre has no stretch)" (L338). Stops there.
10. **Almost-all gives chains.** "Proof by the disjointness of rung sets (parent_unique) and an induction on chain depth whose saving does not erode with depth." (L347-348). Complete as a conditional theorem; "LadderHyp and DepthHyp cannot follow from any almost-all statement; root-freeness is the whole difference." (L335-336)
11. **Short intervals land inside the exponent-e window.** "At x = (s-1)^e the hypothesis lands a twin pair within (s-1)^(e-1) of (s-1)^e, inside the window of width at least 2e (s-1)^(e-1)." (L357-359). **Stops at L361:** "The square ladder alone would need theta <= 1/2."
12. **Good step under the dichotomy.** "under both, a twin centre with a rung has a rung that has a rung (two distinct rungs a < b; the first twin centre after a is a rung and consecutive with a)." (L394-395). Complete conditional on the two hypotheses.
13. **The window statement from the ladder.** "the largest twin centre `<= q` has a rung past `q` below `(q+1)^2`" (L387-388). Complete conditional on LadderHyp.
14. **An unstruck member in the window is prime.** "a member coprime to 6, above `q`, at most `q^2`, with no gear factor is prime." (L418-419). Complete; the covering hypothesis it feeds is open (L422-425).
15. **Widening.** "below its own square a gear strikes only its home column or a column a smaller gear already strikes"; "a twin slot is unstruck in every machine whose gears stay below its members" (L449-451). Complete (kernel).
16. **A single-hole run aligns into a full run.** "a run of machine q with a single hole becomes a fully struck run of the next machine q' at a translate (periodicity and the Chinese remainder theorem), so G_1(q) <= F(q')" (L451-453). **Stops at L455:** "the draft's one open lemma is E4."
17. **Field lemmas.** "a gear never strikes adjacent columns"; "two columns struck by the same gear are congruent mod p or at least (p-1)/3 apart"; "at most 2 ceil(L/p) strikes in a run of L"; "a run covered by the next machine holds at most 2 ceil(L/q') holes of the old one - the record sandwich's upper half"; "two gears never paint five consecutive columns, nor four unless they are 5 and 7" (L439-445). Complete (kernel); they lead to the same open lemma E4 (L454-455).
18. **Depth cancels.** "H = 6B/W(x) is independent of the depth x; ordering, steering and the one-level-down candidates move nothing from measured to proved." (L237-238). Stops there: "the open node is the conjecture localised to the squares of twin centres." (L239)
19. **The index maximum is a cube.** "the index is geometric, so its maximum over the twins below a cap is the mean times ln N ~ ln s" (L228-229); "a constant cannot bound a geometric tail's maximum" (L187). Rests on measured laws ("Every density used ... is a heuristic", L204).

LANE 10 COMPLETE
