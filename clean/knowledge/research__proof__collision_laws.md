# research/proof/collision_laws.md

## Objects

- a1. Column, gear, separation, phase (lines 19-20): "Column k is the pair (6k-1, 6k+1). A gear is a
  prime g >= 5 with separation s_g; it strikes the columns k = c_g, c_g + s_g (mod g), where c_g is
  its phase."
- a2. Real separation and short arc (lines 21-22): "The real machine has s_g = 3^{-1} (mod g) (file
  02); the short arc is a_g = min(s_g, g - s_g), and for the real separation 3 a_g = g -+ 1".
- a3. Run (line 24): "A run of L is L consecutive columns."
- a4. max_g(L) (lines 26-32): "the most columns gear g can strike on a run of L, over its phases"; "max_g(L) = 2 floor(L/g) + e, e = 2 if (L mod g) > a_g, 1 if 1 <= (L mod g) <= a_g, 0 if L mod g =
  0."
- a5. joint_max (lines 34-35): "the most columns the pair can strike together (the union), over both
  phases, computed exactly."
- a6. The three deficits (lines 37-47): "c(g, h; L) = max_g(L) + max_h(L) - joint_max(g, h; L) (the
  collision deficit)"; "c_max ... (deficit under joint maximality)"; "c_dis ... (deficit under
  disjointness)"; "c = min(over everything) <= min(c_max, c_dis)".
- a7. The one-orbit reduction (lines 49-54): "by CRT (c_g, c_h) = (t, t) for a unique t (mod gh), so
  quantifying over both phases is the same as sliding a window of length L over one period of the
  fixed pattern U = ({0, s_g} + gZ) u ({0, s_h} + hZ)."
- a8. Onset and permanent onset (lines 56, 221-222): "The onset L0(g, h) is the least L >= 2 with c(g,
  h; L) > 0"; "the permanent onset L1 = 1 + (last zero in [1, gh])".
- a9. Twin pair (lines 58-60): "(g, g+2) with both prime. For the real separation twin gears share the
  short arc ... a_g = a_{g+2} = (g+1)/3".
- a10. Block deficit (lines 62-67): "c_B(L) = sum_{g in B} max_g(L) - joint_max(B; L)".
- a11. The record's price (lines 349-351): "D = sum_g max_g(R) - R is the whole price the record pays; O = sum_g n_g - R is the overlap it actually pays and M = sum_g (max_g(R) - n_g) the shortfall from
  per-gear maximality; D = M + O"; C_all, C_match (lines 355, 363).
- a12. bound_b(K, L) (lines 396-398): "the maximum over every K-set of primes (gears >= L granted 2
  strikes each with no deficit ...) of the best block-b value."
- a13. rho_b(S) (lines 425-428): "sum_g 2/g - max over partitions into blocks of size <= b of sum_B
  (rate of B)", "the asymptotic form of the bound".
- a14. Coherent families c/r (line 303): "s_g = c r^{-1} (mod g) at every gear".

## Laws, each with its status

- b1. Capacity formula (lines 26-32): "Cited, file 20 Lemma 2 (capacity), and it holds verbatim for any
  separation".
- b2. Head collision reproduced (lines 186-189, 147): "c(5, 7; 16), c(5, 7; 22), c(5, 7; 28) = 1, 1,
  2"; "c_max = 1, 1, 2 while c_dis = 1, 2, undefined - at L = 28 gears 5 and 7 cannot strike
  disjointly at all". P1 "CONFIRMED".
- b3. Permanent collision of (5,7) (lines 197-200): "positive at every L >= 21 without exception (the
  last zero of c(5,7;.) in [1, 35] is at L = 20, and R2 makes c >= 4 above 35)."
- b4. Collision period law (lines 204-214, 566-567): "c(g, h; L + gh) = c(g, h; L) + 4 for all L >= 1",
  every pair, every pair of separations; "Proof, one line"; "248,334 instances over 228 real pairs, 0
  exceptions; 67,400 instances with random separations, 0 exceptions". P2 "CONFIRMED, exceptionless
  and proved".
- b5. c(g,h;gh) = 4 (lines 214, 568): "228 pairs | 0".
- b6. c(g,h;L) >= 4 floor(L/gh) (lines 220, 569): "66 pairs, 134,380 instances | 0".
- b7. Block growth law (lines 224-226, 570): "c_B(L + P) = c_B(L) + sum_{g in B} 2P/g - (P - prod_{g in
  B}(g - 2))"; triples "4(g + h + k) - 8", "20 triples, 61,980 instances | 0".
- b9. The shared-arc law (lines 237-246, 572): "If a_g = a_h = a then c(g, h; a + 1) >= 1"; "14,340
  shared-arc configurations ... 0 exceptions; the value is 1 in 13,328 of them and 2 in 1,012"; "Mechanism, and it is a proof".
- b10. Twin onset (lines 248-257, 573-574): "every twin pair collides at L = (g + 4)/3"; "onset L0 ...
  = a + 1, 7 of 7"; "7 of 7 twin pairs have L0 < g; 0 of 246 non-twin pairs do".
- b11. Shared arc and earliest onset under random separations (lines 291-293, 575): "every one of the
  154 with a_g = a_h has the earliest possible onset, while only 441 of the 2,246 without do".
- b13. Triples (lines 321-327): rate "4/(gh) + 4/(gk) + 4/(hk) - 8/ghk"; "c_3 < c_{gh} + c_{gk} +
  c_{hk} at 59,378 lengths, = at 2,252, and > at 350". P5 "CONFIRMED in the rate, not exceptionless at
  finite L".
- b14. Block rate (line 331): "rate of a block B = sum_{g in B} 2/g - ( 1 - prod_{g in B} (1 - 2/g) )".
- b17. The block bound (lines 386-394, 576): "L = |union| <= sum_{blocks B} joint_max(B; L)", "for every
  partition"; "the block bound is never violated by an explicit cover | the 7 recorded covers, blocks
  of size 2 | 0". Section title (line 372): "the block form is a theorem".
- b19. The block-size ladder (lines 430-445, 541-543): "least b with rho_b < 1: K=3:1 K=4:2 K=5:2 K=6:3
  K=7:4 K=8:5 K=9:6 K=10:7 K=11:8 K=12:8"; "no interaction law of bounded order can prove the
  adversarial lemma for all K". Computed for the K smallest gears, K = 3..12.
- b20. The induction increment (lines 466-492): new gear's net rate "(2/q') ( 1 - 2 sum_{g in M} 1/g )",
  "negative from the fourth old gear on"; measured sum_g c(g,q';280) = "21, 23, 16, 13, 12" against
  predicted "25.7, 24.1, 20.2, 18.2, 17.3". P9 "CONFIRMED".

## Regularities whose mechanism is open

- c2. Twin pairs and the permanent onset (lines 269-271): "L1/gh has median 0.424 over the 253 pairs
  and the twin pairs sit at the very top of that range (0.600 to 0.658). A twin pair collides first
  and settles last." mechanism: open for "settles last"; twin L1 = "21, 89, 205, 581, 1149, 2361, 3409"
  (line 255) with no formula.
- c3. Real non-twin pairs: first collision later than random, permanent collision earlier (lines
  282-286, 298-301): normalised onset "median 3.100" against "1.171"; "66 of 114 non-twin pairs have
  their real L1 below the random median, L1/gh 0.360 real against 0.433 random". The shared-arc count
  is given as what decides L0 (lines 313-314); nothing is given for L1.
- c4. The eight coherent families (lines 306-314): "The real family has the latest first collision of
  the eight and the earliest permanent collision (every L1 ratio >= 1)"; "1/5 and 2/5 match the real
  onset exactly while 4/7 collides at 0.575 of it."
- c5. Pairs on the floor (lines 266-267): "53 of 253 pairs have L0 = max(a_g, a_h) + 1 exactly, and
  they are the pairs whose two arcs are close." mechanism: open.
- c6. The record is maximal gear by gear (lines 351-353): "M = 0, 1, 0, 1, 2 against R up to 33, and at
  m17 every one of the five gears strikes its exact maximum. The record's price is overlap and nothing
  else." mechanism: open.
- c7. The pairwise sum and the record's deficit (lines 355-361): "C_all ... 1, 0, 5, 12, 14 against D =
  1, 2, 5, 10, 15"; "the record's whole shortfall from counting is pairwise collision, and the pairwise
  collision numbers predict its size." mechanism: open.
- c8. The 350 super-additive lengths (lines 325-327): "> at 350 ... super-additive lengths exist"; not
  located or characterised.

## Construction arguments

- g1. Two gears are one rigid object (lines 498-503): "By CRT their phase pair is a diagonal translate,
  so a pair of gears has exactly one configuration up to sliding the window ... a fixed periodic
  pattern of period gh with 2g + 2h - 4 marks. Four residues mod gh carry both gears' teeth - the
  four-point shape {0, S_g, S_h, S_g + S_h} - and they are the entire source of collision."
- g2. The growth law (lines 207-211): "adding one full period to the window adds exactly |U| = 2g + 2h
- 4 to every window count, so the maximum rises by exactly that; and 2h + 2g - (2g + 2h - 4) = 4."
  Complete.
- g3. The shared-arc law (lines 242-246): "a run of a + 1 columns has room for exactly one arc of
  length a, at its two ends. A gear of short arc a strikes two columns of that run only as {t, t + a},
  the two ends. So if both gears are maximal they strike the same two columns ... Either way the
  deficit is at least 1." Complete.
- g4. Twin gears share the arc (lines 58-60, 248-249): "3 a_g = g + 1 and 3 a_{g+2} = (g+2) - 1 give
  a_g = a_{g+2} = (g+1)/3"; hence "every twin pair collides at L = (g + 4)/3". Complete.
- g5. The arc floor (lines 507-508): "below the larger short arc neither gear can be forced onto the
  other, so the deficit is 0". One line; see c1, f4.
- g6. The real arcs (lines 275-277, 286-289): "a random separation may have arc 1 (two adjacent teeth),
  which the real separation never has (a_g is even, file 20 Lemma 1)"; "the real arcs are (g -+ 1)/3,
  equal on a twin pair and never equal otherwise".
- g7. The block bound (lines 386-392): "Partition the gear set S into blocks; the union of all strikes
  is inside the union of the blocks' unions".
- g8. "from M =
  {5,7,11,13} on it subtracts more than a gear brings, so it would 'prove' statements that are false."
- g9. The induction increment (lines 488-492): "Under the block form each gear sits in one block and
  collides with at most b - 1 old gears, and the increment stays positive".
- g10. The mechanism of the negative result (lines 512-520): "capacity grows like sum 2/g ~ 2 log log,
  the truncated tail like sum_{pairs} 4/(gh) ~ 2 (sum 2/g)^2 only when all pairs are allowed, and a
  partition allows only K/b of them. The adversary is not beaten by any bounded slice of the
  interactions."
- g11. The candidate (lines 596-601): each pair "is in permanent collision above an exactly computed L1
  <= gh"; "some Omega(K) disjoint pairs ... past their permanent onset would give a deficit growing
  with K".
- g12. The record's overlaps (lines 368-370): "The record's actual pairwise overlaps sum to 1, 1, 7, 12,
  16 against O = 1, 1, 5, 9, 13; the difference is the columns three or more gears strike."
---

## The owner's words

No words are attributed to the human. One formula is attributed to "the brief" (author not stated):

## Open leads

- f1. The candidate (lines 595-601): "CANDIDATE, weak. A statement of the form 'at every L, some Omega(K)
  disjoint pairs of the machine's gears are past their permanent onset' would give a deficit growing
  with K rather than a fixed one ... nothing measured here forbids it, and nothing here supplies it
  either ... Not yet shown."
- f2. Larger blocks (lines 461-464): "block size 5 would reach K = 7 and block size 6 or 7 would reach
  K = 8 if the maximum over all K-sets behaves as the smallest set does (not computed - the exhaustive
  maximum at those sizes is out of budget)".
- f4. The arc floor's status: counted "253 pairs, 5,009 instances | 0" (line 571) and called "a property
  of the real separation" (line 234); the verdict calls it "proved rather than measured" (line 583);
  the only argument written is the line at 507-508.
- f5. The 350 super-additive lengths (line 325) - not followed.
- f6. The twin permanent onsets (line 255) and "collides first and settles last" (line 271) - no law
  sought.
- f7. Line 355-356: "C_all ... tracks D to within 20% at every rung and to within 1 at four of the
  five: 1, 0, 5, 12, 14 against D = 1, 2, 5, 10, 15" (repeated at line 547 as "to within one unit at
  four of five rungs"). Left as written.
- f8. Line 441: "b >= K - 3 from K = 6 on", beside the list "K=11:8 K=12:8" (line 438). Left as
  written.
- f9. Pair counts differ by statement: "g < h <= 97 (253 pairs)" (line 171), growth law "228 pairs"
  (lines 213, 566), floor bound "66 pairs" (line 569); R4 uses "g < h <= 61 (120 pairs)" and 6 twin
  pairs against 7 in R3.
- f10. Line 449-450: "blocks whose period exceeds 9,000,000 are not evaluated, which only weakens the
  bound".
