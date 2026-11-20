# research/proof/branching_identity.md

## Objects

- a1. Machine, openings, gaps (lines 25-27): "Machine M with gears 5 <= q <= y, period P, openings
  op(0) < op(1) < ... < op(N-1) in [0, P) extended P-periodically, cyclic gap sequence gap(n) =
  op(n+1) - op(n) (N gaps per period, sum gap = P)."
- a2. New gear, copies, deletion phase (lines 27-30): "New gear q', c = 6^{-1} mod q', d = 2c, teeth
  {c, -c}. Adding q' makes q' copies of M's period; copy j realises deletion phase r_j = -c - jP (mod
  q') and j -> r_j is a bijection of Z_{q'}".
- a3. Letters and legal words (lines 32-34): "A gap value v is PAD if v = 0 (mod q'), UP if v = +d,
  DOWN if v = -d, BAD otherwise; a word of letters is legal if no two consecutive nonzero letters are
  equal, pads transparent".
- a4. L, J_max, A_kill (lines 34-35): "L(M) is the longest realised legal word of consecutive gap
  letters, J_max = L + 2, A_kill = L + 1".
- a5. The walk coordinate t (lines 37-40): "Write x = r + c + t c with t in {-1, +1} ... PAD keeps t,
  UP takes t from -1 to +1, DOWN from +1 to -1."
- a6. C_r (lines 44-46): "C_r := # { (phase p, index n) : op(n), op(n+1), ..., op(n+r-1) all struck in
  phase p }", "C_0 = q' N".
- a7. n_J, order (lines 46-47): "n_J is the number of gaps of M + q' of order J (fusions of exactly J
  old gaps) per period of M + q'."
- a8. The weight eps_J(n) (lines 49-51): "the number of copies in which those J gaps fuse into exactly
  one gap of M + q': the J - 1 interior openings all struck, the two endpoints not struck."
- a9. The dictionaries (lines 53-56): "D_K(M) is the set of realised K-tuples of consecutive gap sizes; D_K^#(M) is the same with multiplicity and in position order ... K_m(M -> q') is the largest number
  of consecutive old gaps spanned by m consecutive new gaps."
- a10. W_m, Z_m (lines 224-226): "W_m is the number of cyclic gap positions at which the m gaps ...
  form a legal word, and Z_m <= W_m the number at which they are all PAD. W_0 = Z_0 = N."
- a11. A_0, A_d (lines 248-250): "A_0 = #{gaps = 0 (mod q')}"; "A_d = #{gaps = +d or -d}".
- a12. S (line 291): "S := (1/N) sum_{r >= 2} C_r".
- a13. Proviso (H) (line 160): "Some gap of M is not = 0, +d or -d (mod q')."
- a14. Q*_J (line 506): "The largest span a J-run of positive weight attains is Q*_J(M; q')".
- a15. The z-walk (lines 543-546): "for each position and each z in Z_{q'} it reads directly which of
  the following openings survive (an opening at offset o is struck iff z + o in {0, d} (mod q') ...)".
- a16. The counterfactual family (lines 416-418): "20 random members plus the real machine ... teeth at
  +- v_g, v_g uniform in 1..(g-1)/2".

## Laws, each with its status

- b1. Lemma A (lines 167-184): "a new gap of order J in copy p is a zero followed by exactly J - 1
  ones." Proved by the merge law (docs/proofs/05 (D)).
- b2. Theorem 1, the branching identity (lines 186-211, 636): "n_J = C_{J-1} - 2 C_J + C_{J+1}", "C_0 =
  q' N"; "PROVED (2.2) + verified", "8 of 8 rungs, 3 routes; 42 of 42 counterfactual member-rungs".
- b3. Conservation corollary (lines 215-218): "C_1 = 2N ... sum_J n_J = C_0 - C_1 = (q'-2) N the mean
  order is q'/(q'-2)" - "merge_forest's identity, cited in one line"; line 642 "identity (merge_forest,
  cited)".
- b4. Theorem 2 (lines 220-239, 637): "C_r = W_{r-1} + Z_{r-1}" for r >= 1; "PROVED (2.3) + verified",
  "8 of 8 rungs, r = 0..5".
- b5. Derived closed forms (lines 247-262, 638): "C_1 = 2N, C_2 = 2A_0 + A_d, C_3 = W_2 + Z_2, C_4 =
  W_3 + Z_3, C_r = 0 for r > L+1"; "8 of 8 | PROVED (2.3) + verified".
- b6. Tail form (lines 272-282, 639): "sum_{J' >= J} n_{J'} = C_{J-1} - C_J; merges = 2N - 2A_0 - A_d;
  merge fraction = 2/(q'-2) - C_2/((q'-2)N)"; "PROVED (2.4) + verified".
- b7. Max order (lines 283-285, 640): "max order = 1 + D = L + 2 = J_max"; "8 of 8 | PROVED (2.4,
  joining merge_forest and docs/proofs/10)".
- b8. Theorem 3, second moment (lines 287-301, 641): "sum_J J^2 n_J = q'N + 4N + 2 sum_{r>=2} C_r; Var
  = 2[(q'-4) + S(q'-2)]/(q'-2)^2"; "8 of 8 rungs and 42 of 42 member-rungs | PROVED (2.5) + verified".
- b9. Theorem 4, the size side (lines 309-348, 643): "m_{M+q'}(v) = sum_J sum_{span v} eps_J, eps_J in
  {0,1,2} for J >= 2"; "every value at 7 rungs against the direct build; every corpus gate at m31 |
  PROVED (2.6) + verified". Also "eps_J = 0 whenever the first or last gap of the window is PAD |
  structural | PROVED (2.6)" (line 648).
- b11. Truncation error (lines 477-480, 645): "the depth-K truncation error is C_K - C_{K+1} | 8 of 8
  rungs, every K | PROVED (2.4) + verified".
- b12. Theorem 5, closure (lines 532-541, 646): "depth-m dictionary of M + q' from depth-K_m of M, K_m
  <= m J_max | 7 rungs, m = 1, 2, 3, EXACT against the direct build at every one | PROVED (5.1) +
  verified".
- b13. K_m tracks J_max (lines 561-564, 647): "7 rungs | measured, 0 exceptions".
- b14. (H) (lines 162-165): "verified at all 8 rungs", A_0 + A_d against N "2 / 3, 0 / 15, 6 / 135,
  72 / 1,485, 1,088 / 22,275, 11,784 / 378,675, 243,816 / 7,952,175, 8,022,924 / 214,708,725".
- b15. P6, variance percentile (lines 116, 420-433): "CONFIRMED: 0.190 at both rungs, both statistics;
  closed form exact 42 of 42".
- b16. Record law on the dictionary (lines 506-507, 606-608): "F(M + q') = max_{J <= J_max} Q*_J(M;
  q')", "the record law (docs/proofs/09) read on the dictionary"; P10 "CONFIRMED, and made exact"
  (line 120).
- b17. Dictionary sizes (lines 486-502, 685-686): "|D_6(m29)| = 720,527 and |D_4(m29)| = 45,854 are
  new; |D_5(m29)| = 208,668 reproduces the value on record by a different vehicle." Measured.

## Regularities whose mechanism is open

- c1. The values of L (lines 367-381): L = 1, 0, 1, 1, 1, 2, 1, 3 and J_max = "3, 2, 3, 3, 3, 4, 3, 5"
  at the 8 rungs. mechanism: open; "L bounded is open (docs/proofs/10)" (line 619).
- c2. The budget inequality at the 8 rungs (table lines 509-518; line 612): F(M+q') against F(M) + q'
  is 5/9, 7/16, 11/20, 18/28, 25/37, 34/48, 43/63, 58/74. "The budget inequality is max_J Q*_J(M) <=
  F(M) + q' ... nothing above bounds an extreme" (lines 611-613). mechanism: open.
- c3. K_m (lines 561-568, 647): "K_m tracks J_max, not the rung | 7 rungs | measured, 0 exceptions"; "each further new gap costs one or two more old gaps of depth, well short of the worst case J_max
  per new gap." mechanism: open for the shortfall.
- c4. Deep word counts (lines 367-379): A_0 = 0 at the first five rungs, then 86, 6, 2,090; "C_3 ...
  values 0, 0, 0, 0, 0, 62, 0, 13,000"; C_4 "all 0 except 4 at the top rung". mechanism: open.
- c5. Which J carries the record (lines 520-524, 621-622): "J = 2, 2, 3, 2/3, 4, 3, 3 from 7 -> 11
  up"; at the top rung "Q*_3 = 58 beats it: the record at 29 -> 31 is a triple, and depths 4 and 5
  exist but fall back to 55". mechanism: open (see f1).
- c6. Dictionary growth (lines 497-501): "geometric with a falling ratio (m29: 17.8, 9.8, 6.4, 4.6,
  3.5) ... the legality and the sizes both bite"; "a factor 1.7-2.6 per rung at J = 2". Named, not
  derived.
- c7. The family percentile (lines 420-423): the real machine at "0.190" at both rungs 11->13 and
  13->17. The equality of the two percentiles is explained (lines 429-430); the mechanism offered for
  the low value is line 410-412 (see g4); tested at two rungs only.

## Construction arguments

- g1. (H) (lines 162-163): "(H) says exactly that not every opening of M can be struck in one phase,
  since if all were, every gap would be a letter." Verified at 8 rungs; no general proof of (H)
  stated.
- g2. Lemma A (lines 170-184): "By the merge law ... the openings of M + q' inside copy p are exactly
  the n with s_n = 0 ... the gap sequence is N-periodic in the tiled index ... because the copies are
  consecutive blocks of the same period." Complete.
- g3. The phase count (lines 232-239): "A legal word with at least one nonzero letter admits exactly
  one starting tooth ...; an all-PAD word admits both, and the two give distinct phases because d != 0
  (mod q'). So the count per position is 2 (all pad), 1 (legal, some nonzero letter) or 0 (illegal)". Complete.
- g4. The small variance (lines 409-412): "the real teeth have 3a = q' -+ 1, so a is about q'/3 and the
  letters are never the common small sizes. That is the whole mechanism of the small variance". Stops
  there; measured against the family at two rungs.
- g5. What enters the order distribution (lines 264-268): "Nothing else about M enters: not its sizes,
  not its period, not its record."
- g6. The endpoints (lines 337-348): "x_0 = x_1 - g_1 is struck iff g_1 = (t_1 - t_0)c for some t_0 in
  {-1, +1}, i.e. iff g_1 = 0 (PAD) or g_1 = t_1 d"; "x_0 and x_1 are each struck in exactly 2 of the q'
  copies and their struck sets overlap in 2, 1 or 0 copies". Complete.
- g7. Closure (lines 536-541, 573-577): "Each J_i <= J_max, so K <= m J_max."
- g8. "the depth J_max =
  L + 2 is bounded only if L is ... the bare half of L is capped forever (docs/proofs/12) and the
  padded half is not"; "a per-J bound would have to hold at every J <= J_max simultaneously - which is
  exactly the chain statement, node R1.2."
- g9. The onset (lines 584-589): the existing transfer's "over-generation is exactly the closure's
  fault ... the onset measures the cost of forgetting which windows are realised together, not the
  cost of the free phase."
- g10. No one-class counterpart (lines 702-704): "in one class every deleted point is = 0 mod the new
  prime, so there are no letters and no alternation".
- g11. The child's leverage (lines 729-731): "the whole object is now local: the maximum is over
  realised K-windows with a {0,1,2}-valued weight, so a bound on the extremes is a statement about the
  old dictionary's realised windows, not about the period." Stopped there (child named, not worked).
---

## The owner's words

- d1. Lines 6-7: "The owner flagged the identity as interesting." (Reported, not quoted.)
- (The document also cites "the brief": line 569 "the brief's scan range for the depth-2 question was
  J = 2, 3, 4, 5; at 19 -> 23 the least depth is K_2 = 6, OUTSIDE that range"; line 632 "item 6". Not
  attributed to the human and not quoted.)

## Open leads

- f1. The child (lines 726-734): "Child named ... is max_{J <= J_max} Q*_J(M; q') bounded by F(M) + q'
  for every M, given that the depth is L + 2 and the weights eps_J are 0, 1 or 2? ... The natural next
  step is the pair (J, span) frontier - for each J, the largest span with eps_J > 0 - whose values are
  tabulated in 4.4 and whose collapse at J = 4, 5 at the top rung (58 -> 55 -> 55) is the same
  collapse merge_forest measured in Rest(a)." Not picked up in this document.
- f2. A finite summary of the state (lines 616-618): "a bound would need a finite summary of the state
  that is closed under the step"; "none is exhibited here" (line 754).
- f3. What it does settle is that nothing
  else stands in the way: there is no second, independent source of depth growth."
- f5. The family was run "at rungs 11 -> 13 and 13 -> 17" only (line 416); closure (z-walk) at "rungs
  5->7 .. 23->29" only (line 139), the top rung not included.
- f6. The scorecard gives "K_2 - K_1 = 1, 1, 1, 1, 1, 2, 2" (line 119); the text gives "K_2 - K_1 = 1,
  2, 1, 1, 1, 2, 2" (line 565) and the table's 7->11 row has K_1 = 2, K_2 = 4 (line 551).
- f7. Line 520: "The record is never carried by J = 1 (a corollary of F strictly increasing)" - stated
  in one clause, the cited fact not located.
