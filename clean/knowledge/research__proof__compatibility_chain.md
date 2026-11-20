# research/proof/compatibility_chain.md

## Objects

- a1. The tooth-counterfactual family (lines 34-36): "machine M = {5..p}, gears q, teeth at +-v_q with
  v_q in 1..(q-1)/2; incoming gear q' with tooth v', letters a = min(2v', q' - 2v'), b = q' - a. The
  real machine is v_q = round(q/6)."
- a2. Separation s_q and its gauge (lines 38-43): "Gear q's two struck classes are +-v_q, so their
  difference is +-2 v_q. Write s_q = 2 v_q (mod q). The sign is a gauge: which of the two teeth is
  called 'first' is the mirror"; "the real machine has 3 s_q = +-1 (mod q) at every gear".
- a3. Admissible rational (lines 45-48): "a pair of integers (r, c) with 1 <= r, c <= B, gcd(r, c) =
  1, and both r and c coprime to every gear of the machine".
- a4. (r,c)-coherent gear (lines 48-50): "Gear q is (r,c)-coherent iff r s_q = c or r s_q = -c (mod
  q)."
- a5. Compatible pair (lines 52-54): "A pair of gears (g, h) is compatible at (r,c) iff both are
  (r,c)-coherent, which is exactly the record's identity at that pair: r (S_g + S_h) = c (mod gh) with
  S_g = CRT(s_g, 0), S_h = CRT(0, s_h), up to the per-gear gauge."
- a6. Core size k and incompatibility count I (lines 56-63): "k(member) = max over admissible (r,c) of
  #{q in G : q is (r,c)-coherent}"; "I(member) = C(n,2) - C(k,2) = the number of gear pairs not
  compatible under the best single rational"; "the incompatible pairs are the pairs with at least one
  gear outside a maximum core. I = 0 iff every gear takes the same rational separation."
- a7. The bound B (lines 63-65): "B = 30 is the branch's default (it covers every coherent family of
  W3, whose rationals are c/r with r <= 13); B = 200 is run as a robustness row."
- a8. Coherent members and the two coherent sub-families (lines 78-80, 162-163): "every coherent family
  member built from an admissible rational"; "the coherent sub-family at 23 -> 29, incoming tooth
  pinned | 71 members"; "the fully coherent sub-family at 23 -> 29 (incoming gear coherent too) | 47
  members".
- a9. The one-off sub-family (lines 72-73, 105-107, 164): "the 'one gear off the rational' sub-family,
  with that gear free"; "'compatible in all but one gear' at 23 -> 29, pinned incoming tooth,
  exhaustive (every admissible rational x every gear x every value of that gear's tooth)"; "2,627
  members".
- a10. The matched control (lines 107-108, 165): "a size-matched random pinned control run in the same
  script so the base rate is measured, not assumed"; "2,627 members, fixed seed 46 (the only sampled
  row)".
- a11. Budget violators and the budget inequality as used here (lines 170-171, 206): "the budget
  inequality being max(F_2, max_J Q*_J) = F(M + q') <= F(M) + q' by the attainment identity"; "Budget
  violators = chain violators (max_J Q*_J > F + q') plus pair violators (F_2 > F + q')."
- a12. The pair diagonal D_gh and delta_gh (lines 114-116): "D_{gh} = CRT(s_g, s_h) (mod gh) (the
  diagonal of the four struck residues {0, S_g, S_h, S_g + S_h}) and delta_{gh} = min(D, gh - D)".
- a13. The two diagonals d+ and d- (lines 332-334): "Two gears strike four residues mod gh, a translate
  of {0, S_g, S_h, S_g + S_h}; that rectangle has TWO diagonals, d+ = CRT(s_g, s_h) and d- = CRT(s_g,
  -s_h), and coherence fixes only d+ = c r^{-1} (mod gh)."
- a14. The diagonal ratio rho (lines 346-347): "rho = min_pairs min(d+, gh - d+)/gh orders the members
  (real machine rho = 0.3273; 8/1 has rho = 0.0324)".
- a15. The resonance count (lines 355-356): "res = #{old gears q : a = +-2 v_q (mod q)}".
- a16. Tooth distance (lines 368-370): "sep_q / q = min(s_q, q - s_q)/q, which the real machine holds
  at 0.2857-0.4783 (minimum 2/7 at gear 7)".
- a17. rmax and rmin (lines 389-392): "rmax = min_pairs max(d+, d-)/gh (the gauge-free form of N-S3;
  real machine 0.3273)"; "rmin = min_pairs min(d+, d-)/gh".

## Laws, each with its status

- b1. The record cited on entry (lines 7-9, 22-24): "the real machine's separations are compatible
  under CRT, r (S_g + S_h) = c (mod gh), 32,490 pair-checks with 0 exceptions"; "compatibility does not
  drive F (branch 6) and does not drive K (W3)". Status as cited from W3 of the_wall.md and
  separation_drives_K.md N-S2/N-S3.
- b2. PK1, the gate (lines 139, 179-193, 402-405): "I = 0 on the real machine at every level, with and
  without the incoming gear, always at the same rational (r, c) = (3, 1)"; "CONFIRMED: k = n at all
  twelve rows"; "the CRT form r(S_g+S_h) = c mod gh checked directly at the 36 pairs of m29+31, 0
  failures; 71 / 47 coherent members at m19 / m23, 0 with I > 0". Section 6 status: "This is 6 u_q = q
  -+ 1 restated at the composite modulus - W3's N-S2, kernel-backed; noted, not new."
- b3. N-S3 (lines 116-118, 191-193): cited: "for compatible separations at the rational c/r, delta =
  min(c, r-c)/r * gh up to O(1), so for the machine delta >= gh/3 at every pair, 0 exceptions in
  4,095"; here "min(D, gh - D) >= gh/3 at each" of the 36 pairs of m29 + 31, "0 failures".
- b4. The machine eats its own denominators (lines 195-200, 406-409): "The admissible rationals of
  {5..q} are exactly those whose numerator and denominator are 3-smooth or have all prime factors
  above q; the count at B = 30 is 203, 155, 125, 97, 71, 47 at m11 .. m29+31. 1/3 survives at every
  level only because 3 is in the anchor. Exact, 0 exceptions, and new."
- b5. Distinct rationals, distinct members (lines 200-202, 410-411): "Distinct admissible rationals give
  distinct coherent members up to B = 30: 25/25, 97/97, 71/71, 47/47 at m17, m19, m23. First collisions
  at B = 60 (463 of 469)." Measured.
- b7. The three compatible violators (lines 228-236): "Three recorded budget violators have I = 0 ... All three re-verified by a direct sieve of the full M + q' period": m11 + 13, rational 29/18, teeth
  (1,1,5), v' = 1, budget 24, direct F(M+q') 25, excess +1; m17 + 19, rational 8/1, teeth (1,3,4,4,4),
  v' = 4, separations 2, 6, 8, 8, 8, budget 38, direct 40, excess +2; m17 + 19, rational 6/1, teeth
  (2,3,3,3,3), v' = 3, separations 4, 6, 6, 6, 6, budget 37, direct 38, excess +1.
- b8. The real m17 control (lines 241-242): "F = 18, max_J Q*_J = 25, budget 37, direct F(M+19) = 25."
- b10. Bound robustness (lines 267-280): rationals / coherent members / violators at B = 10, 30, 60,
  120, 240: m17 "25 / 25 / 2 (8.0%)", "97 / 97 / 2 (2.06%)", "469 / 463 / 3 (0.65%)", "2,347 / 2,237 /
  8 (0.36%)", "10,271 / 7,491 / 24 (0.32%)"; m19 "25 / 25 / 0", "71 / 71 / 0", "395 / 395 / 2 (0.51%)",
  "2,049 / 2,045 / 5 (0.24%)", "9,263 / 9,069 / 11 (0.12%)"; family rates 0.278% and 0.135%. Exhaustive at each bound.
- b11. PK4, the coherent sub-families at 23 -> 29 (lines 142, 289-295, 412-413): "71 | 0" and "47 | 0"; "Every coherent member at 23 -> 29 satisfies the budget inequality: 0 of 118 (71 pinned + 47 fully
  coherent). True, and by the measured base rate not evidence of anything." Verdict: "CONFIRMED and
  uninformative as pre-registered".
- b12. PK5, the one-off sub-family (lines 143, 301-309): "coherent in all but one gear, v' pinned |
  2,627 | 1 (chain) | 0.038%"; "random pinned control, seed 46 | 2,627 | 0 | 0.000%". The violator:
  "teeth (2, 2, 1, 2, 8, 7, 5), v' = 5, a = 10 ... the odd gear is 19, moved from v = 3 to v = 7. F =
  34, F_2 = 45, budget 63, Q*_4 = 65 ... k = 6 of 8, I = 13." Verdict: "CONFIRMED".
- b14. The 2f member's violating run (lines 319-323): "openings of M at 8,676,260 + offsets (0, 18, 28,
  47, 62), gaps (18, 10, 19, 15), span 62 against budget 61 ... the word is the literal (a, b) = (10,
  19) and the kills alternate teeth exactly as T3 requires. The flanks are 18 and 15."
- b16. The two diagonals (lines 332-338): "coherence fixes only d+ = c r^{-1} (mod gh). For the machine
  d+ = 3^{-1} = (gh +- 1)/3, never short - that is N-S3 - but d- satisfies 3 d- = CRT(1, -1) and is an
  arbitrary residue: at (5, 7) the real machine's d- is 12 and the folded distances inside its pattern
  are 2, 5, 7, 12." Stated status: "The reason is exact".
- b17. Rate by rho bin (lines 346-350): "at m17, B = 240, the rate by rho bin is 0.279% on [0, 0.05),
  0.562% on [0.05, 0.10), 0.901% on [0.10, 0.15), then 0 over the 31 members above 0.15". Measured.
- b18. Resonance (lines 356-361): m17 "the cell res = 5 (every old gear resonant) has 7 members and 2
  violators, 28.6% against the family's 0.278% - a factor 103"; m19 "res = 5 201 members 0, res = 6 7
  members 0, res = 4 2,289 members 1 (0.044%), while res = 2 carries the highest rate (0.202%)". Stated status: "not a law".
- b19. PK7, tooth distance (lines 145, 372-385): m19 chain violators by min_q sep_q/q: "[0.00, 0.05)
  12,960 | 9 | 0.069%", "[0.05, 0.15) 102,720 | 158 | 0.154%", "[0.15, 0.25) 24,720 | 18 | 0.073%",
  "[0.25, 0.30) 1,800 | 8 | 0.444%", "[0.30, 0.45) 360 | 0 | 0.000%"; tail gears q >= 17 "rates 0.13,
  0.17, 0.16, 0.09, 0.20, 0.07, 0.04, 0.12, 0.10% across the nine bins". Verdict: "CONFIRMED".
- b20. rmax and rmin (lines 389-392): rmax "has no violator above 0.2471 at m19 and none above 0.2605 at
  m17 - but only 598 and 302 members sit above 0.25, expected violators 0.8 and 0.8"; rmin "puts the
  real machine at 0.0186, INSIDE the violators' range [0, 0.042]". Measured, exhaustive on m17 and m19.
- b21. The m23 (T)+(L) sweep (lines 158, 214, 223-224): "22,400 rows"; "also carries a PAIR violator
  that prover C's log did not print (F_2 > F + 29 at teeth (1,2,3,3,1,3,9)), so that sub-family has 4
  budget violators, not 2."
- b22. PK8 (lines 146, 400-416): "five, listed in section 6" - b2, b4, b5, b11 and b13 above.

## Regularities whose mechanism is open

- c1. The shape of the compatible violators (lines 244-245, 354-355): "in all three the incoming letter
  a EQUALS the common separation (a = 8 = s_q; a = 6 = s_q; a = 2 = s_5 = s_7 = s_13)". One clause is
  given ("a step of a carries one tooth of every gear onto its other tooth simultaneously"); how that
  produces the violation is not given; "it is recorded as the shape, not as a rule" (line 361).
- c2. The fully coherent cell at m17 against m19 (lines 256-257, 260, 271-272, 425-427): m17 "97 / 2 /
  2.062%", "7.4 times the family rate", at B = 10 "25 / 25 / 2 (8.0%)"; m19 "71 / 0", "25 / 25 / 0"; "coherence is a liability there, not a protection. At m19 it is neutral". mechanism: open for the
  difference between the two levels.
- c3. The zero-violator top bins (lines 257, 349-350, 378, 389-391): k = 7 at m19 "71 / 0"; rho "0 over
  the 31 members above 0.15"; tooth distance "[0.30, 0.45) 360 | 0"; rmax "no violator above 0.2471 at
  m19 and none above 0.2605 at m17". The document's reading (lines 394-397): "the region of the family
  where no violator lives is the region where almost no members live ... an expected violator count
  below one." mechanism: open; left undecided.
- c4. The coherent members at 23 -> 29 (lines 289-295, 412-413): "0 of 118 (71 pinned + 47 fully
  coherent). True, and by the measured base rate not evidence of anything."
- c5. Members with (T) in the 23 -> 29 sweeps (lines 289-292, 301-304): the columns "with (T)" = 6, 4,
  280, 394 and "violators with (T)" = 0, 0, 0, 0. Tabulated; not commented on.
- c6. The m23 (T)+(L) budget violators (lines 214, 415-416): all four have "k = 4 x4 of 8", and "Every
  incompatible pair ... contains a moved gear ... The same holds at all four m23 (T)+(L) budget
  violators." mechanism: open.
- c7. The tooth-distance bin of the real machine (lines 377, 380): "[0.25, 0.30) 1,800 | 8 | 0.444%"; "The bin containing the real machine's own value carries the HIGHEST rate". mechanism: open.
- c8. rmin (lines 391-392): the violators' range is "[0, 0.042]" and the real machine sits at "0.0186,
  INSIDE" it. mechanism: open.
- c9. The rates that rise (lines 349, 359-360): rho bins "0.279% ... 0.562% ... 0.901% ... rising where
  there is support"; at m19 "res = 2 carries the highest rate (0.202%)". mechanism: open.

## Construction arguments

- g1. The separation is one rational (lines 38-43): "Gear q's two struck classes are +-v_q, so their
  difference is +-2 v_q ... the real machine has 3 s_q = +-1 (mod q) at every gear (6 u_q = q -+ 1),
  i.e. s_q is the same rational one third at every gear once the gauge is fixed." Complete as stated.
- g2. The machine eats its own denominators (lines 47-48, 68-74, 195-200): "r must be invertible mod
  gh, as the record's identity requires; c = 0 mod q would put the two teeth on top of each other"; "r and c must be coprime to every gear, so the rationals available to a machine {5..q} are exactly
  those whose numerator and denominator are 3-smooth or have all prime factors above q: the machine
  eats its own denominators as it grows ... The machine's own rational 1/3 survives every level because
  3 belongs to the ANCHOR, not to the gears - the only reason a coherent separation exists at all."
  Complete as stated ("Exact, 0 exceptions, and new", line 409).
- g3. What compatible separations forbid (lines 116-123): "for compatible separations at the rational
  c/r, delta = min(c, r-c)/r * gh up to O(1), so for the machine delta >= gh/3 at every pair"; hence
  the prediction of "a configuration no compatible member can have at that pair".
- g4. The two diagonals (lines 332-341): "Two gears strike four residues mod gh, a translate of {0, S_g,
  S_h, S_g + S_h}; that rectangle has TWO diagonals ... and coherence fixes only d+ ... but d-
  satisfies 3 d- = CRT(1, -1) and is an arbitrary residue".
- g5. The integer rationals (lines 343-348): "the compatible violator 8/1 has d+ = 8 at EVERY pair (the
  coherent diagonal is the integer c itself when r = 1), the shortest possible - the opposite extreme
  from the machine's 1/3 - and it violates; the 1/2 coherent member, whose d+ = (gh+1)/2 is LONGER than
  the machine's, does not."
- g6. Resonance (lines 354-355): "All three compatible violators have the incoming letter equal to the
  common separation, so a step of a carries one tooth of every gear onto its other tooth
  simultaneously."
- g7. The violating run (lines 321-323): "The two interior openings that q' kills sit at residues 0 and
  10 mod 29 with the middle opening at 10: the word is the literal (a, b) = (10, 19) and the kills
  alternate teeth exactly as T3 requires." Stated at the one instance; not taken further.

## The owner's words

No words are attributed to the human in this document. Quoted or reported instructions whose author
is not stated, with

## Open leads

- f2. The anti-diagonal (lines 337-338): "The short overlaps a violating chain uses live on the
  anti-diagonal, which no compatibility statement constrains." Nothing further is asked of d- except
  the two statistics rmax and rmin of 5.2.
- f3. The resonance shape (lines 356-361): the m17 cell "2 violators, 28.6% ... a factor 103"; "recorded as the shape, not as a rule." Not followed.
- f4. The surviving fact (lines 446-449): "the anchor is what makes a coherent separation available at
  all - the machine's gears exclude themselves as denominators, so 1/3 is available only because 3 is
  anchor and not gear". Kept ("worth keeping", line 431, is said of the two positive halves); no use is
  made of it here.
- f5. Face C (lines 451-453): narrowed "by one more candidate"; what the arithmetic is, is not said.
- f6. The undecided zero cells (lines 257, 261-263, 349-350, 378, 389-391, 412-413): k = 7 at m19 (71
  members), "(k = 7, (T)) has 6 members and (k = 6, (T)) has 280", rho above 0.15 (31 members), tooth
  distance [0.30, 0.45) (360 members), rmax above 0.25 (598 and 302 members), the 118 coherent members
  at 23 -> 29 - each a zero with expected count below one, none decided either way.
- f7. Coherent violators at the wider bounds (lines 273-275): m19 "395 / 395 / 2", "2,049 / 2,045 / 5",
  "9,263 / 9,069 / 11"; m17 "469 / 463 / 3", "2,347 / 2,237 / 8", "10,271 / 7,491 / 24". Counted; not
  listed or described (section 2.3 describes three members, all found at B = 30).
- f9. The 1/2 coherent member (lines 345-346): "whose d+ = (gh+1)/2 is LONGER than the machine's, does
  not" violate. One member; level not stated; not followed.
- f10. The m23 (T)+(L) sweep's pair violator "that prover C's log did not print" (lines 223-224): "so
  that sub-family has 4 budget violators, not 2." Recorded here only. (Within this lane,
  chain_from_teeth.md section 2.6, where that sweep was to be filled in, is unfilled - section 4, f1
  above.)
- f11. The robustness bound: pre-registered "B = 200 is run as a robustness row" (lines 64-65); run at
  "B = 10, 30, 60, 120, 240" (lines 161, 269-275). Left as written.
- f12. PK2's scored clause: pre-registered "{5, 7, 13}, so k = 3, I = 18 of 21 pairs" (lines 87-88);
  result "core {5, 7, 13, 29}, k = 4 of 8, I = 22 of 28 pairs" (line 218), scored "CONFIRMED on the
  second" (line 140). Left as written.
- f14. Lines 329-330 name four pairs of the real m23 run - (5,7), (5,11), (5,13), (5,17) - and close
  "five pairs below gh/3"; the scorecard has "5 of 21 at m23" (line 144). Left as written.
- f15. "k = n at all twelve rows" (line 139) and "12 rows, 0 exceptions" (line 403); the table of 2.1
  has six rows (lines 184-189). Left as written.
- f16. Line 201 gives four figures "(25/25, 97/97, 71/71, 47/47)" and line 411 assigns them to "m17,
  m19, m23"; line 198 labels the count sequence "at m11, m11+13, m13+17, m17+19, m19+23, m23+29", line
  408 "at m11 .. m29+31", and the table (lines 188-189) has 47 at both m23 + q' and m29 + q'. Left as
  written.
