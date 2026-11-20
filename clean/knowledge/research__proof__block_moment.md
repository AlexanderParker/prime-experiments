# research/proof/block_moment.md

## Objects

- a1. The machine (line 50): "The machine M = {5..q}: for each prime 5 <= g <= q the two column
  classes +-6^{-1} (mod g)."
- a2. The interval and the window (lines 51-52): "I = an interval of L consecutive columns (for the
  real machine, the window W(q) = (q'^2-1)/6)."
- a3. The budget eta and alpha_i (lines 56-59): "eta = sum_i min{ M_i^(1), M_i^(2) / (4 delta_i (1 -
  delta_i)) } < 1"; "alpha_i(x) is the proportion of the PART containing x that gear i strikes."
- a4. Congruence fibres and the collapse lemma of r51 (lines 59-62): "the parts are the congruence
  fibres (classes mod Q_{i-1} = g_1...g_{i-1}) ... once Q_{i-1} >= L each part is a single column,
  alpha in {0,1}, M^(2) = M^(1), and the method degrades to the union bound sum 2/g, which busts 1 at
  four gears."
- a5. Arithmetic blocks (lines 64-68): "I is cut into n = ceil(L/beta) consecutive runs of beta
  columns, and alpha_i(B) is the fraction of block B struck by gear i among the columns of B still
  uncovered before gear i"; three rules for beta (fixed; c g_i; geometric mean of the gears used).
- a6. S_i, C_i, U_i, B_i and the reweighted measure P_i (lines 180-188): "S_i the set of columns gear
  i strikes, C_i = S_1 ∪ ... ∪ S_i, U_i = I \ C_i the survivors, and B_i = S_i \ C_{i-1} the columns
  NEWLY covered at stage i"; P_i defined part by part at lines 186-188.
- a7. The block budget eta_B and the block inequality (BI) (lines 190-193).
- a8. rho, the strike-rate excess (lines 228-229, 252-253): "alpha_i(B) = |U_{i-1} ∩ S_i ∩ B| /
  |U_{i-1} ∩ B| = (2/g_i) rho_i(B)"; "rho_i = alpha_i g_i/2".
- a9. The three envelopes (lines 367-369): "LD = the generous local-density reading, CAP = the only
  unconditional reading s = beta - sum_{j<i} 2 ceil(beta/g_j), CRT+LD = LD with the terms 4/g^2
  wherever Q_{<g} g <= beta is provable".
- a10. The a priori (phase-adversarial) term (lines 104-107, 346): "alpha_i(B) <= min(1, 2
  ceil(beta/g_i) / s_{i-1}(B))"; with fair density "the term is ((2/g)/Pi_{<g})^2".
- a11. beta_c, beta*, L* (lines 282-283, 34-35, 406): "beta_c = least block length above which eta_B
  stays below 1, by an integer scan"; block threshold beta* against r51's fibre L*.
- a13. Head, room, tail (lines 504-517): head = "the gears with Q_{<g} g <= L, for which the block
  contains every class mod Q_{<g} g and alpha = 2/g up to an edge error"; room = 1 - head.

## Laws, each with its status

- b1. Block inequality for any partition (lines 190-215, 672): "proved, per-part algebra" (mass
  preservation; loss bound, BBMST Lemma 3.3; distortion, BBMST Lemma 3.5). E1 "CONFIRMED" (line 146).
- b2. Lemma (support) (lines 240-243, 673): "With delta_i = 1/2, if alpha_j(B) <= 1/2 at every earlier
  stage then P_{i-1} is uniform on U_{i-1} ∩ B and zero on B \ U_{i-1}"; "proved, one line".
- b3. eta_B(beta = 1) = the covered fraction (lines 248-250, 674): "proof + 12 checks", "exact
  identity"; values "0.84918, 0.88005, 0.91512, 0.93858, 0.95117 at q = 59..997".
- b4. eta_B(beta = L) = sum_i (2/g_i)^2 rho_i^2 (lines 251-253, 537).
- b5. eta_B(beta = L) < 1 on the window with real teeth (lines 338-339, 675): "q = 5..599, all 107
  primes ... exact, 0 exceptions, max 0.36673".
- b6. eta_B(beta = L) - sum 4/g^2 <= 0.0197 (line 676): "q = 5..599 | 107 | exact, worst at q = 29".
- b7. eta_B(beta = L) < eta_I(fibre) (line 677): "q = 7..599 | 106 | exact, ratio 1.047 -> 4.796".
- b8. eta_B >= 1 on a fully covered stretch (lines 450-464, 678): "m11..m31, all tested beta | 63 |
  exact, no failure"; "The bound is never tight above beta = 1: the smallest value above beta = 1 is
  1.183 (m13, beta = 3)."
- b9. The a priori block budget >= 1.078 after six gears (lines 360-361, 679): "every machine {5..q},
  q >= 19, every beta, every L | proof (terms positive, cumulative 1.07813 at g = 19) | exact". E3
  "CONFIRMED to the fourth decimal" (line 148).
- b10. Block term exceeds collapsed fibre term (lines 396-398, 680): "13 <= g <= 467 | all 86 primes
  in range (contiguous; below at g = 5, 7, 11 and again from g = 479) | exact". E4 "CONFIRMED".
- b11. CAP envelope passes the gate (line 681): "K = 1..12 | 12 | exact"; Its whole reach is beta* = 3, 9, 72 at K = 1, 2, 3" (lines 444-446).
- b13. Gear ordering (lines 475-477, 683): "moves the block budget by <= 1.15x and the fibre L* by >=
  10^13 | q = 59..997 | 5 | exact". E6 "CONFIRMED".
- b16. E7 (line 152): "CONFIRMED"; "The unconditional HEAD of the budget is 3-5 gears (0.275 .. 0.312
  of the budget) and the adversary is 1.77x to 3.19x over the room left".
- b17. The ceiling and the conditioning (lines 221-232, 498): "The ceiling is free" (0.36404 to
  0.36407 at q = 997, measured); "The ceiling costs the fifth decimal; the conditioning costs a factor
  7 to 8.5." "A block is a union of full classes mod Q_{i-1} g_i exactly when Q_{i-1} g_i | beta, and
  then rho = 1 is a theorem; otherwise it is an assumption."
- b18. (BI-unconditional) (lines 636-641): "unconditional (no equidistribution input) and its reach is
  beta <= 72 at three gears and nothing at four or more ... it covers 0% of the window at every
  machine from m13 on."
- b19. (BI-conditional) (lines 643-648): "the machine {5..q} leaves an opening in its window whenever
  sum_{5<=g<=q} (4/g^2) rho_g^2 < 1. Unconditional for the gears with Q_{<g} g <= W(q) (three to five
  gears, worth 0.275 .. 0.312)"; conditional for the rest.
- b20. Longest blocked run (lines 420-422): "the longest blocked RUN is 1, 4, 6, 10, 17, 24 at m5..m19,
  one less than F = 2, 5, 7, 11, 18, 25" ("verified against the exact period scan").

## Regularities whose mechanism is open

- c1. rho_g near 1 beyond the provable range (lines 659-660): "rho_g = 1.000 to three decimals for
  every gear up to 23 at q = 997 (far beyond the provable range, which stops at 17)". mechanism: open. Table of first departures (lines 521-526): "first g with |rho-1| > 1% / 5% / 20%" = "53 / 79 / 197"
  at q = 997.
- c2. Middle band: mechanism: open.
- c3. eta_B(L) flat at sum 4/g^2 (lines 338-340, 676): "107 machines, eta_B >= 1 at none of them; the
  largest excess over sum 4/g^2 is 0.01969 at q = 29"; "the block budget is flat at 0.365". The
  identity eta_B(L) = sum (4/g^2) rho_g^2 is given; why the weighted rho stays near 1 is not.
- c4. max rho below the threshold (lines 537-539): "Measured maxima 1.349 (q = 199) and 1.520 (q =
  997)" against "1/sqrt(sum 4/g^2) = 1.6631". Measured at five machines (table lines 521-526: max rho
  1.4901, 1.4823, 1.3489, 1.4587, 1.5203); mechanism: open.
- c5. The machine's use of the room (lines 514-517): "the real machine's gears above it use 0.053 to
  0.084 of that room (a thirteenth to an eighth)". mechanism: open.
- c6. beta_c (lines 301-303): "beta_c is tiny: 12 columns at q = 199, 26 at q = 997 ... The exact
  budget is below 1 for blocks far shorter than the record." mechanism: open.
- c7. Variable rules (lines 308-317): "beta_i = 16 g_i is within 0.008 of the whole-interval optimum
  at every machine"; the fibre-length rule has true loss ".400" at all five machines. mechanism: open
  beyond "it is the arithmetic-block image of the fibre partition".
- c8. The head ratio (line 365): "(2/g)/Pi_{<g} sits at 0.40 +- 0.04 for the whole head". The decay
  "Pi_{<g} ~ c/(log g)^2" is named; the near-constancy over the head is not derived.

## Construction arguments

- g1. The fibre collapse (lines 550-552): "A congruence fibre of the interval has L/Q_{<g} columns and
  shrinks by a factor g_j at every gear, so it is a single column after four or five gears and alpha
  is {0,1}-valued: the second moment IS the first moment (r51's collapse)." Complete as stated.
- g2. Blocks never shrink (lines 552-554): "An arithmetic block never shrinks - it has beta columns
  for ever - so alpha_i(B) stays a genuine fraction at every gear, and if the survivors are struck at
  their fair rate it stays at 2/g_i."
- g3. CRT on a fibre (lines 212-214): "a fibre is a full class mod Q_{i-1}, so by CRT it meets each
  class of g_i equally often and alpha_i = 2/g_i on every fibre, for free." Complete as stated.
- g4. The ceiling (lines 221-225): "A block of beta consecutive columns meets each class mod g either
  floor(beta/g) or ceil(beta/g) times, so |S_i ∩ B| = 2 beta/g_i + theta, |theta| <= 2". Ends "The
  ceiling is free."
- g5. The conditioning (lines 226-236): "rho_i(B) = 1 only if the survivors of the lower gears are
  equidistributed in the classes of g_i INSIDE the block. A block is a union of full classes mod
  Q_{i-1} g_i exactly when Q_{i-1} g_i | beta, and then rho = 1 is a theorem; otherwise it is an
  assumption."
- g6. The a priori budget (lines 361-365): "alpha is a CONDITIONAL rate, so its numerator is a share of
  the block and its denominator is a share of the survivors, and the survivors thin out like Pi_{<g} ~
  c/(log g)^2 while the strikes do not." Ends at the sixth gear: cumulative "1.07813" (line 356).
- g7. Ordering (lines 477-480): "Increasing order is optimal for fibres, because the collapse count at
  length L is #{i : g_1...g_{i-1} >= L} and the small gears delay it. For blocks the ordering is nearly
  irrelevant ... there is no collapse point to move."
- g8. Top gears (lines 540-541): "by the time the top gears act, most of what they would strike is
  already struck." Not taken further (see f1).
- g10. The gate (lines 419-422): "A(K) ... is the longest opening-free STRETCH, i.e. the gap between
  consecutive openings, so K primes actually cover A(K) - 1 consecutive columns".
---

## The owner's words

none. (No words of the human are quoted. The document refers to "the brief" at lines 219, 245 and
498-499 - "named as the brief asks", "the plain counting fraction the brief defines", "That answers
the brief's question 4 with numbers" - without quoting it or attributing it. The quotation at lines
4-8 is from the parent document distortion_method.md.)

## Open leads

- f1. The rho profile (lines 659-664): "That profile has structure worth a child branch ... Whether
  rho_g is a function of g/q alone is the obvious first question and is not answered here."
- f2. The undecided gap (lines 650-653): "the machine is a factor 8 to 13 inside the room, the
  adversary a factor 1.8 to 3.2 outside it. Nothing between the two is decided by any counting
  argument on the tree".
- f3. The gap between eta_B and the true loss (lines 154-157, 297-300): "the gap between eta_B and the
  true loss is the object the method actually pays for" - named, not taken further.
- f4. The parallel with consistency-over-degree / moment-degree-ceiling (lines 590-594): "noted, not
  re-derived".
- f5. The count of gate evaluations is written three ways: "60 evaluations, R6" (line 150), "63
  evaluations, no failure" (line 462), and the R6 table rows list 6, 7, 9, 9, 11, 11, 11 values (lines
  454-460); section 7 uses 63 (line 678).
- f7. Line 398 writes the crossover condition as "(2/g)/Pi^2 < 1" while the term elsewhere is
  "((2/g)/Pi_{<g})^2" compared with "2/g" (lines 107, 115-116); left as written.
