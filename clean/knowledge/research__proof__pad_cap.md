# research/proof/pad_cap.md

## Objects

- a1. **The anchored machine and the next gear's letters** (lines 21-23): "`M = {5..y}` the anchored machine on columns, period `P`, `N` openings, cyclic gap sequence; `q'` the next gear, `u = 6^{-1} mod q'`, `d = 2u mod q'`, `a = min(d, q' - d)` (the letter floor `a_L`), `b = q' - a`".
- a2. **Legal letter; classes PAD / UP / DOWN** (lines 25-26): "A gap value `v` is a legal letter iff `v mod q' in {0, d, -d}`; class `PAD` (`0`), `UP` (`+d`), `DOWN` (`-d`)."
- a3. **Legal word; realised; `L(M)`** (lines 26-28): "A word of letters is legal iff no two consecutive nonzero letters are equal (pads transparent ...). A legal word is realised in `M` if it occurs as consecutive gaps of `M`. `L(M)` is the longest realised legal word."
- a4. **Bare letters** (line 30): "`a` and `b`: the only legal values below `q'`."
- a5. **Padded letter; `L_pad` (brief) and `L_pad0` (class 0 only)** (lines 31-36): "a legal letter that is not bare, i.e. a legal value `>= q'`: `k q'` (PAD), `a + k q'` and `b + k q'` (`k >= 1`)."
- a6. **`L_bare`, `L_pad`, `L`** (lines 37-38): "`L = max(L_bare, L_pad)`".
- a7. **The PAD alphabet `A_pad(M)`; the legal alphabet `A_leg(M)`** (lines 39-41): "the set of padded letters realised as gap sizes of `M` (with multiplicities)".
- a8. **The small alphabet; a skip letter** (lines 42-50): "The small alphabet is `{a, b, q'}`: the bare letters and the single pad `q'`. A skip letter is any other padded letter (`2q'`, `a + q'`, `b + q'`, ...)."
- a9. **The multiplier `m`; tooth classes 0 and 1** (lines 44-48): an opening's "offset from `x_0` is `m q'` (start tooth, class 0) or `s + m q'` (other tooth, class 1) with `s in {a, b}` fixed by the start tooth."
- a10. **The skeleton** (lines 51-52): "the pair `(S_0, S_1)` of multiplier sets, `|S_0| + |S_1| = L + 1`, `S_0 ni 0`."
- a11. **Level-`k` admissible word; `L^{(k)}(M)`; `k_L(M)`** (lines 53-56): "every `k` consecutive letters form a realised legal `k`-word"; "`k_L(M) := min {k : L^{(k)} = L}`, the order at which `L` is decided."
- a12. **`CORRCAP_3(c)`** (lines 57-63): "the longest legal word over the small alphabet with values `a_c = aOfClass(c)`, `b_c = c - a_c`, `q' = c` (mod 35 is all that matters) whose prefix-sum walk from some `r in E_35` stays in `E_35` ... i.e. fits gears 5 and 7; `infinity` if the walk can cycle."
- a13. **"Size-feasible"; spectral hole** (lines 212, 230-231): "'size-feasible' means a legal value `<= F(M)`"; holes `41 = 10 + 31` at m29 and `82 = 2 * 41` at m37.
- a14. **`L_small`, `L_skip`** (lines 239, 254-255, 542): table columns; "`L_skip = 1` at m31 and m37 is the single skip letter standing alone."
- a15. **Corridor carrier** (lines 231, 334-338): the set of start residues mod 35 a shape can sit on, e.g. "the corridor carrier of the shape `(0, 29)` is exactly `{3}`".
- a16. **The counting cap's quantities** (lines 116-120, 373-374): "the interior `S - L` columns are struck and the capacity `sum_{g in M} max_g(S + 1)` (docs/proofs/20 Lemma 2) bounds what the gears can strike"; junction need = the `2(L+1)` neighbour columns `x_i +- 1`.
- a17. **The pad letter's (order, value) mass / fusion order** (lines 423-435): the count of each padded letter by the order of the fusion that produced it at the closure step.
- a18. **The graph `G_c`** (lines 482-483): "the finite graph `G_c` on states `E_35 x {last nonzero class}` with the three class steps".
- a19. **`Omega_{5,7}(n)`, `Omega_{5,7}(n; r)`** (lines 516-521, 566-567): "the most that `n` consecutive terms of an AP with step coprime to 35 can put into `E_35`"; values 1, 2, 3, 3, 3, 4, 5, 6, 6, 6, 7, 7, 8, 8, 9, ..., 15 at `n = 35`.
- a20. **The pullback machine `M^{(q')}`** (lines 550-558): "`S_j` is a set of openings of a two-tooth machine on the multiplier line - the pullback `M^{(q')}` of `M` along the tooth AP, same gears, separations `2u_g q'^{-1}` - restricted to `[0, T]`".
- a21. **`T`** (line 558): "`T = floor((F(M+q') - 2)/q')`, because the word's span is at most `F(M+q') - 2`".
- a22. **`Omega_M(n)`** (lines 559-560): "the most openings the pullback can have in `n` consecutive multipliers over all its phases".
- a23. **`CC(q', F(M), F(M+q'))`** (lines 600-607): "the longest legal word over the legal values `<= F(M)` with span `<= F(M+q') - 2` whose offsets fit gears 5 and 7", computed by "a dynamic programme on `(span used, residue mod 35, last nonzero class)`".
- a24. **"The shadow"** (lines 144-151, 711-712): what the growth of the PAD alphabet follows; the candidates tested are the merge forest's depth, the record's composition, the corridor mod 35, the gear-5 lock.

## Laws, each with its status

- b1. **E1, the small-alphabet cap** (lines 470-485): "Every legal word realised in `M` over the small alphabet `{a, b, q'}` has length at most `CORRCAP_3(c)`, and `CORRCAP_3(c) <= 8` for every class. In particular `max(L_bare, L_small) <= 8` for every machine and every scale." Status: proof given, "QED" (line 485); "proved, uniform" (line 441, 786); "exceptionless at 14 of 14 corpus rungs and tight at m29 and m53" (line 787). Acyclicity of `G_c` "checked for the 48 classes, and forced by the density mechanism of 3.3 below, which gives `<= 25` by hand" (lines 484-485). No kernel name; formalisation listed as open (lines 845-846).
- b2. **`CORRCAP_3` table** (lines 447-466): "Finite at every class. Distribution over the 48 classes: value 2 at 4 classes, 3 at 16, 4 at 12, 5 at 10, 6 at 4, 8 at 2 (classes 103 and 107); never 7." Computed, all 48 classes. Gears 11 and 13: "lowers the maximum of no class mod 210: the value at every lift equals the value at the class" (480 and 5,760 classes computed).
- b3. **The density statement behind E1** (lines 513-527): "`n <= |S_0| + |S_1| <= 2 Omega_{5,7}(n)`, and `2 Omega_{5,7}(n) < n` from `n = 27` on (`26 < 27`): `m_max <= 25`, hence `L + 1 <= 52` crudely, and finiteness is proved by hand".
- b4. **Gear 5 alone does not cap the small alphabet** (lines 527-529): "the pattern `(s, q', q', q' - s, q', q', ...)` puts each class on the residues `{0, 3, 4}` mod 5 for ever (three of five, the AP lemma satisfied), and it is gear 7 that breaks it."
- b5. **The split** (lines 540-544): "`L_pad(M) = max( L_small-padded(M), L_skip(M) )`, `L_small-padded <= CORRCAP_3(q' mod 210) <= 8`".
- b6. **E2, the skeleton law** (lines 562-575): "`L + 1 = |S_0| + |S_1| <= 2 Omega_M(T + 1)`, `T = floor((F(M+q') - 2)/q')`, and `Omega_M(n) <= Omega_{5,7}(n; q' mod 35) <= Omega_{5,7}(n)`"; "A gear `g >= 2n + 1` can be phased off any window of `n` multipliers ... so only the gears `<= 2n` bite". Proof given, "QED"; "Consequences, all proved" (line 577).
- b7. **The regime statement** (lines 579-583, 726-728): "`L <= 5` whenever `F(M + q') <= 5 q' + 1` (i.e. `T <= 4`), by gear 5 alone". Proved (a consequence of E2). Corpus: `T = 1, 1, 1, 2, 2, 2, 2, 2, 2` at m19..m53.
- b8. **The uniform cap row** (lines 584-591): `L <= 2 Omega_{5,7}(T + 1) - 1` = 3, 5, 5, 5, 7, 9, 11, 11, 11, 13, ... at `T = 1, 2, ...` against docs/proofs/11's `2T + 1`; "`(6/7) T + O(1)` against `2T + 1` from `T = 3` on".
- b9. **The per-class value** (lines 592-596): "`3, 3, 3, 5, 3, 5, 5, 5, 3` at m19..m53 against `L = 2, 1, 3, 3, 2, 2, 2, 4, 3`: it holds at 9 of 9, and it is tight at m29 (`(10, 21, 10)`) and at m53 (`(20, 98, 20)`)".
- b10. **E3** (lines 606-627): "`L(M) <= CC(q', F(M), F(M+q'))`". "Nine of nine, slack 0 or 1 at every rung, tight at m29 and m53 - and at m53 the cap's own witness is the realised skip word." Status: a finite DP per rung; "should be left as a certificate" (lines 847-848). "E3 is still not uniform" (lines 625-626).
- b12. **P2, the PAD alphabet** (lines 227-235): "CONFIRMED at all ten rungs, value for value. The PAD alphabet is empty to m17 and is `{23}, {29}, {31}, {37, 49}, {41, 55, 68}` at m19..m37."
- b13. **P3, small alphabet to m37** (lines 671-679): "every realised legal word of length `>= 2` at m5..m37 is over the small alphabet - 0 exceptions in every word of every period and dictionary"; the four m37 skip 2-words "all absent from the complete `D_2(m37)`"; "The skip half enters the record at m53".
- b14. **P6, the skeleton reading** (lines 312-319): "no class has a run of four multipliers (the AP lemma), and a consecutive-opening jump of `>= 2` - or a jump of 1 with the class changing from 0 to 1 ... occurs exactly on the skip words." Confirmed "on every word computed and every corpus word". Corrected wording: "what the small alphabet forbids is a jump `>= 2` between consecutive openings, so the union `S_0 u S_1` is the whole interval `[0, m_max]`."
- b15. **P5, the counting cap** (lines 386-396): "The capacity exceeds the need at every word (it must: the word is realised), by a factor between 1.4 and 2.2"; "A count of strikes caps nothing about a word, at any rung".
- b16. **P8, letter count** (lines 691-698): "`L_pad <= |A_pad|` at 5 of 5 and tight at 4 of 5"; "`|A_pad|` is the number of legal values in `[q', F(M)]`, about `3 F(M)/q' - 2`".
- b17. **P1 instrument gates** (lines 195-205, 252): "`F = 2, 5, 7, 11, 18, 25, 34` at m5..m23 and `43, 58, 88` at m29, m31, m37"; ten of ten `L`, ten of ten `L_pad0`; "complete dictionaries, `loss = 0`, `over0 = 0` at all three rungs" (line 190).
- b18. **Skip thresholds** (lines 654-656): "A skip letter needs `F(M) >= q' + a` (the letter `a + q'`) or `>= 2q'`; a skip word of length 2 needs `F_2(M) >= 2q'`".
- b19. **Cost of growth** (lines 634-641): "with gears 5 and 7, `L >= 6` needs `T >= 5`, i.e. `F(M + q') >= 5 q' + 2`; `L >= 8` needs `T >= 6`; `L >= 10` needs `T >= 7`"; "on the whole corpus `L` is at the corridor's cap or one below it".
- b20. **"Every cap ... is a function of `F/q'`"** (lines 693-698): "the letter count (`|A_pad| ~ 3F(M)/q'`), the letter-aware span cap (`2T`, docs/proofs/11), the skeleton count (`2 Omega(T+1) - 1`, E2), the exact corridor+span cap (`CC`, E3). They differ in the constant, `3`, `2`, `6/7`".
- b21. **The budget's summed rate** (lines 720-722): "`F(M+q') <= F(M) + q'` summed gives `F <= sum of the gears`, i.e. `F/q' <= pi(q') - 2`, no constant."
- b22. **`CORRCAP_3(59) = 2`** (lines 502-509): "the corridor carriers of those words are empty (`pc_skip.py`)"; the eight zero 3-words over `{20, 39, 59}` at 53 -> 59 (line 740).
- b23. **Cited, not re-derived** (lines 65-73): "`J_max = L + 2` and the same-tooth lemma (docs/proofs/10); `L_bare <= PSORD <= 5` (docs/proofs/12); `L <= 2 floor((F(M+q') - 2)/q') + 1` ... (docs/proofs/11); the corridor `E_35`, the AP lemma (no four openings in AP with difference coprime to 5) ...; the record's `CORRCAP` row `4, 2, 3, 5, 25, 25, 11, 5` at 19->23 .. 47->53 and infinite from 53->59; the collision laws (docs/proofs/21: twin gears collide at `(g+4)/3`)".
- b24. **Sole strikers inside the pad letter** (lines 329-333): "Every gear of `M` is a sole striker inside the pad letter, at 6 of 6 instances at m19 ..., 6 of 6 at m23 ..., and 2 of 3 at m29". Measured on the instances analysed.
- b25. **Start residues inside the carriers** (lines 334-339): "The gap 29 at m23 starts at residue 3 mod 35 at all 6 occurrences"; gap 31 at m29 "starts at 2, 7 or 32 at all 400 positions sampled"; "The start residue mod `q'` is unconstrained (all 31 residues occur at m29)".
- b26. **Pad letters' fusion orders** (lines 426-439): table of order 1..5 masses; "The pad is an ordinary product of the forest: shallow, and once `q' <= F(M)` mostly inherited or two-fold."

## Regularities whose mechanism is open

- c2. Lines 416-421: "The record's middles are padded exactly at the two rungs where `L_pad(M) = 2` and nowhere below ... at both rungs the longest padded word is the record's middle.
- c3. Lines 621-622, 639-640: E3's slack is "0 or 1 at every rung" (9 of 9); "on the whole corpus `L` is at the corridor's cap or one below it". mechanism: open for why the machine reaches the cap or one below.
- c4. Lines 230-233, 713-714: the size-feasible legal values missing from the spectrum are "the one or two nearest the record" (41 at m29, 82 at m37); both "have non-empty corridor carriers ... so their absence is the cover half - a 40-column blocked stretch two below the record 43, an 81-column one seven below 88 - not a residue exclusion." mechanism: open for the absence is given beyond "the cover half".
- c5. Lines 672-677: at m37 "none of the four [skip 2-words] is realised although each has a corridor carrier of four residues ...: what excludes them is the cover half (two adjacent near-record gaps, 27 + 55 or 14 + 68 = 82 against `F_2 = 90` ...)". mechanism: open beyond that.
- c6. Lines 329-333: every gear a sole striker inside the pad at 6 of 6 (m19), 6 of 6 (m23), 2 of 3 (m29). Referred to "L4's sense (docs/proofs/19 ...)" for m19, m23; "at m29 it is twelve below and the law no longer holds."
- c7. Lines 360-363: "the two letters share 3 to 5 needed gears (always including 5)" at m31; at m37 the pad 41 "needs 9 or 10 of the ten gears".
- c8. Lines 368-369: "The junction between the two letters ... has gear 5 on at least one side at 11 of the 12 instances shown, and gear 7 on the other side at 8."
- c9. Lines 340-341: "The columns `x_0 - 1` and `x_L + 1` next to the word's ends are struck by gear 5 or 7 in every instance but one".
- c10. Line 448: `CORRCAP_3` takes the values 2, 3, 4, 5, 6, 8 over the 48 classes, "never 7". mechanism: open for the missing value or for which classes carry 8 (103, 107).
- c11. Line 709: "a run of 3 appears exactly at `(43, 43)`, `(47, 47)`, `(18, 35, 18, 35)`, `(18, 35, 53)`, `(35, 18, 53)` - the words of length `>= 2` at m41..m47 - and nowhere on the ladder to m37".
- c12. Lines 294, 766: "`(27, 41)` realised exactly once per period" at m37 (while `(14, 41)` occurs 1,525 times). A datum with mechanism: open.
- c13. Lines 336-337: "The gap 23 at m19 starts at residue 5 or 7 (carrier `{2, 5, 7}`; residue 2 unused in the six analysed)".
- c14. Lines 593-596 and 621: the per-class cap and `CC` are both tight at exactly m29 and m53.

## Construction arguments

- g1. Lines 44-50 (why "skip"): "Every opening of the word is on one of the two teeth of one phase, so its offset from `x_0` is `m q'` ... or `s + m q'` ... Over the small alphabet the multiplier `m` of consecutive openings rises by 0 or 1 ...; a skip letter jumps `m` by `>= 2` in one step, or by 1 with a class change in the wrong direction, i.e. it passes over a tooth column that `M` has blocked." Used through to E1 and E2.
- g2. Lines 475-485 (E1's proof): "A word realised at the opening `x` has offsets ... that are all openings, so `x + o_i mod 35 in E_35` for every `i` ... Hence the word is a walk in the finite graph `G_c` ...; `CORRCAP_3(c)` is the length of the longest walk, which is finite because `G_c` is acyclic ... Nothing depends on `M` beyond gears 5 and 7. QED".
- g3. Lines 513-533 (the mechanism of E1): "Over the small alphabet every consecutive pair of openings differs by 0 or 1 in the multiplier `m`, so `S_0 u S_1 = {0, 1, ..., m_max}` ... Each class is an arithmetic progression of difference `q'` in the column, so in any window of `n` consecutive multipliers it holds at most `Omega_{5,7}(n)` openings"; "at the small alphabet the union of the two classes must be everything, and 15/35 + 15/35 < 1 is already a contradiction; the larger gears only thin a set that is already too thin."
- g4. Lines 527-529 (gear 5 cannot do it alone): the `{0, 3, 4}` pattern "for ever (three of five, the AP lemma satisfied), and it is gear 7 that breaks it."
- g5. Lines 550-575 (E2, the pullback): "The column `x_0 + s_j + m q'` is open in `M` iff for every gear `g` `m != (+-u_g - x_0 - s_j) q'^{-1} (mod g)`, two forbidden residues mod `g` at separation `2 u_g q'^{-1} mod g`. So `S_j` is a set of openings of a two-tooth machine on the multiplier line".
- g6. Lines 579-581 (`L <= 5`): "five consecutive multipliers meet every residue mod 5 once, two are teeth, so `Omega_5(5) = 3` and `L + 1 <= 6`." Holds while `T <= 4`;
- g7. Lines 567-569: "A gear `g >= 2n + 1` can be phased off any window of `n` multipliers (its two teeth fit in the complement), so only the gears `<= 2n` bite". Used as the reason the larger gears add at most a unit (lines 590-591); the exact `Omega_M` with all gears is left open (lines 839-843).
- g8. Lines 386-396 (the counting cap): "The capacity exceeds the need at every word (it must: the word is realised)"; the pre-registered cap "reads `L + 1 <= capacity / 2`, which is `>= S/5` by gear 5 alone and so never below `L`."
- g9. Lines 259-265 (the palindrome): "At m29 the only realised 3-word is the palindrome `(10, 21, 10)` ...; its two overlaps `(21, 10)` and `(10, 21)` are realised, but the 4-words they could form ... each need `(21, 10, 21)`, which is not realised, so the 3-window table already has no legal 4-walk."
- g10. Lines 315-318: "a small-alphabet word CAN skip a multiplier in one class ... because a pad in class 1 carries the multiplier past a class-0 slot; what the small alphabet forbids is a jump `>= 2` between consecutive openings".
- g11. Lines 654-656 and 672-677 (skip words by size): "a skip word of length 2 needs `F_2(M) >= 2q'`"; at m37 the four candidates fit by size and by corridor and are unrealised.
- g12. Lines 711-724 (the shadow): "Every padded letter is a legal value in `[q', F(M)]` ... Every padded WORD lives on two tooth APs of step `q'` inside a span `<= F(M+q') - 2` (E2) ... The small alphabet cannot use the span (its union must be everything, and `2 * 15/35 < 1`); the skip letters can".
- g13. Lines 338-339: "The start residue mod `q'` is unconstrained (all 31 residues occur at m29): the pad is not tied to a phase of the incoming gear, as the copy law requires."
- g14. Lines 624-627 (E3): "the span cap is what removes the 25s (at 37 -> 41 the letters `<= 88` allow a 25-walk in `E_35`, the span `<= 89` allows three letters). E3 is still not uniform: `CC` grows with `T` like E2's count, since a walk of `T + 1` multipliers per class is what the span permits."
---

## The owner's words

- d1. Lines 175-178: "(The owner's own prediction on record, `objects_ledger.md` O-M1: 'a uniform cap on `L_pad` of the shape of the bare cap - a residue obstruction on the padded alternation'. P4 is that prediction made exact, for the small-alphabet half; P3 says whether the half the record has seen is that half.)"
- d2. Lines 32-33, 702 ("the brief", not marked as the owner's words): "This is the brief's definition" of a padded letter; "The brief's four candidates, one concrete test each" (merge forest's depth, the record's composition, the corridor mod 35, the gear-5 lock). All four tested in section 6 (lines 704-709); result at lines 711-712: "the record in gear units, `F(M)/q'` (letters) and `T = floor((F(M+q') - 2)/q')` (words)."

## Open leads

- f1. Lines 835-839: "(i) The cover half of the skip words at m41, m43, m47: are `(29, 57)`, `(14, 72)` at m41, `(31, 63)`, `(16, 78)` at m43 and `(35, 71, 35)` at m47 realised? Size permits all of them; the corridor permits all of them (carriers non-empty); only a copy-law scan or a CRT search decides, and the answer says at which rung the skip half begins (m53 is only an upper bound)."
- f2. Lines 839-843: "(ii) The exact `Omega_M` with all gears (not only 5, 7, 11, 13) for the pullback separations `2u_g q'^{-1}` ... which would sharpen E2 for `T >= 6` and say whether the arc floor (docs/proofs/21 Theorem 3, a real-teeth fact) has a pullback analogue."
- f3. Lines 843-845: "(iii) The class-1 range refinement of E2 (`m <= floor((F(M+q') - 2 - s)/q')` for class 1, docs/proofs/11's PARITY step), a unit at most."
- f4. Lines 845-848: "(iv) Formalisation: E1 is `BareAlt` of docs/proofs/12 with one more letter and the same 48-class `decide`; E2's inequality is the tooth rule along an AP plus a counting lemma about APs in `E_35`, both within the kernel's reach; E3 is a finite DP per rung and should be left as a certificate." Not done in this document.
- f5. Lines 73, 307, 668: "`(35, 71, 35)` undecided at m47".
- f6. Lines 666-668, 677-678: skip letters and skip 2-words at m41, m43, m47 "(not on record)"; "possibly at m41..m47, which no census reaches".
- f7. Lines 356-358: "The full m37 scan (about 2.3 h) was not run" (copies 0..599 of 33,263 scanned, 1.8 % of the period).
- f9. Lines 729-731: "if it grows like `log q'` (the Jacobsthal scale), `T = 5` is reached only far above m53". Stated conditionally; no test.
- f10. Lines 250: m37 row is "depth 2; corpus 2", `k_L` "3 (from corpus `L = 2`)"; the ladder at m37 is depth 2 only (line 190: 2,053 rows).
- f11. Line 669: at m53 the skip letters realised as gaps are "98, 118 at least" (79 and 138 not stated).
- f12. Lines 231-233: the holes 41 (m29) and 82 (m37): absence attributed to "the cover half"; no further work on why those blocked stretches do not occur.
